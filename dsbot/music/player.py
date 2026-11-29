import discord
import yt_dlp
import asyncio
import logging
from threading import Lock, current_thread
from discord.player import AudioPlayer
from discord.sinks.errors import RecordingException
from discord.utils import MISSING
from discord.voice import VoiceClient
from discord.voice.receive.reader import AudioReader
from discord.voice.receive.router import PacketRouter, SinkEventRouter
from dsbot.music.tts import StreamingTTS


def _filter_tts_speaking_error(record):
    if record.msg == 'Speaking call in player failed' and record.exc_info and record.exc_info[2]:
        # Pycord logs inside _speak, which callers can invoke from any thread.
        player = record.exc_info[2].tb_frame.f_locals.get('self')
        if isinstance(player, AudioPlayer):
            report = getattr(player.source, '_report_speaking_error', None)
            if report is not None:
                report(record.exc_info[1])
                return False
    return True


class RecordingAudioReader(AudioReader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stop_once = Lock()  # Each reader is used for one recording.

    def stop(self) -> None:
        if self.active and self._stop_once.acquire(blocking=False):
            super().stop()


class RecordingVoiceClient(VoiceClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reader_stop = Lock()
        self._recording_sink = None

    def start_recording(self, sink, callback=None, *args):
        if not self.is_connected():
            raise RecordingException('not connected to a voice channel')
        if self.recording_is_stopping():
            raise discord.ClientException('Already recording audio')
        try:
            reader = RecordingAudioReader(sink, self, after=callback, args=args)
        except Exception:
            sink.cleanup()
            raise
        reader.stop_requested = False
        with self._reader_stop:
            sink.reader = self._reader = reader
            self._recording_sink = sink
            try:
                reader.start()
            except Exception as error:
                reader.error = error
                try:
                    self._connection.remove_socket_listener(reader.callback)
                    # Pycord's public stop is a no-op before start sets active.
                    reader._stop()
                finally:
                    self._reader = MISSING
                return
        if reader.stop_requested or reader.error is not None:
            self.stop_recording()

    def is_recording(self) -> bool:
        reader = self._reader
        return reader is not MISSING and reader.is_listening()

    def recording_is_stopping(self):
        return (self._reader is not MISSING or self._reader_stop.locked()
                or (self._recording_sink is not None and not self._recording_sink.finished))

    def stop_recording(self):
        reader = self._reader
        if reader is MISSING:
            return
        caller = current_thread()
        if isinstance(caller, (PacketRouter, SinkEventRouter)) and caller.reader is not reader:
            return  # An old worker must never stop a replacement reader.
        reader.stop_requested = True
        if not self._reader_stop.acquire(blocking=False):
            return  # Pycord waits for the router inside stop; joining here would deadlock.
        try:
            if self._reader is reader:
                super().stop_recording()
        finally:
            self._reader_stop.release()

    start_listening = start_recording
    stop_listening = stop_recording

    def stop(self):
        # Preserve Pycord's playback stop and use the same guarded path for receive.
        if self._player:
            self._player.stop()
        if self._player_future:
            self.loop.call_soon_threadsafe(self._set_future_result_if_pending, self._player_future, None)
        if self._reader is not MISSING:
            self.stop_recording()
        self._player = self._player_future = None


#Класс загрузки видосика
class YTDLSource(discord.PCMVolumeTransformer):

    ytdl_format_options = {
        'format': 'bestaudio/best',
        'outtmpl': '%(extractor)s-%(id)s-%(title)s.%(ext)s',
        'restrictfilenames': True,
        'noplaylist': True,
        'cookiefile': 'cookies.txt',
        'verbose': True,
    }

    ffmpeg_options = {
        'options': '-vn',
        'before_options': '-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5',
    }

    ytdl = yt_dlp.YoutubeDL(ytdl_format_options)

    def __init__(self, source, *, data, volume=0.5):
        super().__init__(source, volume)
        self.data = data
        self.title = data.get('title')
        self.url = data.get('url')

    @classmethod
    async def from_url(cls, url, *, loop=None, stream=False):
        loop = loop or asyncio.get_event_loop()
        data = await loop.run_in_executor(None, lambda: cls.ytdl.extract_info(url, download=not stream))

        if 'entries' in data:
            data = data['entries'][0]

        filename = data['url'] if stream else cls.ytdl.prepare_filename(data)
        return cls(discord.FFmpegPCMAudio(filename, **cls.ffmpeg_options), data=data)

#Сам диджей
class Music:
    NOT_IN_VOICE_CHANNEL = "Вы не в голосовом канале!"
    
    def __init__(self, bot, chat):
        self.bot = bot
        self.queues = {}
        self.chat = chat
        self.guild_voice_client = {}

    def check_queue(self, member, guild_id):
        if self.queues.get(guild_id):
            voice = member.guild.voice_client
            source = self.queues[guild_id].pop(0)

            def after_playing(error):
                if error:
                    print(f'Player error: {error}')
                if len(self.queues[guild_id]) > 0:
                    self.check_queue(member, guild_id)
                else:
                    asyncio.run_coroutine_threadsafe(voice.disconnect(), self.bot.loop)

            voice.play(source, after=after_playing)
            voice.source.volume = 0.5

    async def join(self, message):
        if message.author.voice is None:
            await message.reply(self.NOT_IN_VOICE_CHANNEL)
            return

        channel = message.author.voice.channel
        voice_client = discord.utils.get(self.bot.voice_clients, guild=message.guild)
        if voice_client is None:
            voice_client = await channel.connect(cls=RecordingVoiceClient)
        elif voice_client.channel != channel:
            await voice_client.move_to(channel)
        self.guild_voice_client[message.guild] = voice_client
        return voice_client

    async def leave(self, message):
        voice_client = discord.utils.get(self.bot.voice_clients, guild=message.guild)
        if voice_client is not None:
            await voice_client.disconnect()
        else:
            await message.reply("Я не в голосовом канале!")

    async def play(self, message, url):
        if message.author.voice is None:
             return await message.reply(self.NOT_IN_VOICE_CHANNEL)

        channel = message.author.voice.channel
        voice_client = discord.utils.get(self.bot.voice_clients, guild=message.guild)
        if voice_client is None:
            voice_client = await channel.connect(cls=RecordingVoiceClient)
        elif voice_client.channel != channel:
            voice_client = await voice_client.move_to(channel)


        player = await YTDLSource.from_url(url, loop=self.bot.loop, stream=True)
        
        if message.guild.id not in self.queues:
            self.queues[message.guild.id] = []
        
        if voice_client.is_playing():
            self.queues[message.guild.id].append(player)
            return await message.reply(f"Добавлено в очередь: {player.title}")
        else:
            voice_client.play(player, after=lambda e: self.check_queue(message.author, message.guild.id))
            
    async def say(self, message, text, *, wait=False):
        if message.author.voice is None:
             return await message.reply(self.NOT_IN_VOICE_CHANNEL)
        vc = self.guild_voice_client[message.guild]

        if vc.is_playing() or vc.is_paused():
            print('TTS: Ответ пропущен, воспроизведение уже занято')
            return
        channel_id = getattr(vc.channel, 'id', None)
        user_id = message.author.id

        def log_source_error(error):
            print(f'Voice ERROR: tts_source channel={channel_id} user={user_id} error={type(error).__name__}')

        def playback_finished(error):
            if error is not None:
                print(f'Voice ERROR: tts_playback channel={channel_id} user={user_id} error={type(error).__name__}')

        source = StreamingTTS(text, on_error=log_source_error)
        source._report_speaking_error = playback_finished
        logging.getLogger('discord.player').addFilter(_filter_tts_speaking_error)
        try:
            finished = vc.play(source, after=playback_finished, wait_finish=wait)
        except Exception:
            source.cleanup()
            raise
        if wait:
            player = vc._player  # Pinned Pycord has no playback-only stop API.
            try:
                await asyncio.shield(finished)
            except asyncio.CancelledError:
                # VoiceClient.stop() also stops the receive sink in pinned Pycord.
                player.stop()
                source.cleanup()
                await finished
                raise
        
            

    def pause(self, message):
        voice_client = discord.utils.get(self.bot.voice_clients, guild=message.guild)
        if voice_client.is_playing():
            voice_client.pause()

    def resume(self, message):
        voice_client = discord.utils.get(self.bot.voice_clients, guild=message.guild)
        if voice_client.is_paused():
            voice_client.resume()


    def stop(self, message):
        voice_client = discord.utils.get(self.bot.voice_clients, guild=message.guild)
        if voice_client is None:
            return
        if voice_client.is_playing() or voice_client.is_paused():
            voice_client.stop()
            if message.guild.id in self.queues:
                self.queues[message.guild.id] = []
        elif voice_client.is_recording():
            voice_client.stop_recording()

    def skip(self, message):
        voice_client = discord.utils.get(self.bot.voice_clients, guild=message.guild)
        if voice_client.is_playing():
            voice_client.stop()
            self.check_queue(message.author, message.guild.id)


    async def queue(self, message):
        if message.guild.id in self.queues and len(self.queues[message.guild.id]) > 0:
            queue_list = "\n".join([f"{i+1}. {song.title}" for i, song in enumerate(self.queues[message.guild.id])])
            await message.reply(f"Очередь воспроизведения:\n{queue_list}")
        else:
            await message.reply("Очередь пуста")
