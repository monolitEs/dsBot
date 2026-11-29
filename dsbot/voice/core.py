from discord.ext import tasks
from asyncio import CancelledError, get_running_loop
import glob
import os
import re
import time
from copy import copy
from uuid import uuid4
from .transcription import SttError, run_blocking
from .stt import FatalVoiceError
from dsbot.chat.deepseek import LlmError


def write_wav(filename, data):
    with open(filename, 'wb') as file:
        file.write(data)


def _remove_wav(filename, channel_id, user_id, *, fatal=False):
    try:
        os.remove(filename)
    except FileNotFoundError:
        pass
    except OSError as error:
        if fatal:
            raise FatalVoiceError('wav_cleanup', error) from None
        print(f'Voice ERROR: wav_cleanup channel={channel_id} user={user_id} error={type(error).__name__}')


def cleanup_previous_recordings(guild_id, channel_id, user_id):
    filename = re.compile(rf'{guild_id}_[0-9]+_[0-9a-f]{{32}}_[0-9]+\.wav')
    try:
        with os.scandir('.') as entries:
            for entry in entries:
                if filename.fullmatch(entry.name):
                    _remove_wav(entry.path, channel_id, user_id, fatal=True)
    except OSError as error:
        raise FatalVoiceError('wav_scan', error) from None


def _first_utterance(recordings):
    for index, chunk in enumerate(recordings[1:], 1):
        if not chunk.continuation:
            return recordings[:index]
    return recordings


class VoiceCommandInterface:
    
    def __init__(self, voice_client, session, chat, music):
        self.voice_client = voice_client
        self.session = session
        self.chat = chat
        self.music = music
        self._recording_reader = None

    def _in_channel(self, channel_id):
        channel = self.voice_client.channel
        return (not self.session.closed and self.voice_client.is_connected()
                and (self._recording_reader is None or self._recording_reader.is_listening())
                and channel is not None and channel.id == channel_id)

    def start_listening(self, message, sink, user_id, interval=0.05, *,
                        listen_while_speaking=False):
        """Set listen_while_speaking=True to restore reception during TTS."""
        recording_id = f'{message.guild.id}_{user_id}_{uuid4().hex}'
        channel_id = self.voice_client.channel.id
        self._recording_reader = getattr(sink, 'reader', None)
        cancel_on_close = True

        @tasks.loop(seconds=interval)
        async def listening_task(message):
            nonlocal cancel_on_close
            try:
                await self._listen_once(
                    message, sink, user_id, channel_id, recording_id,
                    listen_while_speaking=listen_while_speaking)
            except FatalVoiceError as error:
                cancel_on_close = False
                listening_task.stop()
                print(f'Voice ERROR: {error} channel={channel_id} user={user_id}')
                self._stop_failed_recording(channel_id, user_id)
            except Exception as error:
                print(f'Voice ERROR: listener channel={channel_id} user={user_id} error={type(error).__name__}')

        @listening_task.after_loop
        async def cleanup():
            for path in glob.glob(f'{recording_id}_*.wav'):
                _remove_wav(path, channel_id, user_id)
            try:
                await self.session.reset_detector(release_users=True)
            except Exception as error:
                print(f'Voice ERROR: vad_reset channel={channel_id} user={user_id} error={type(error).__name__}')
            print(f'Voice INFO: recording_stop channel={channel_id} user={user_id}')

        def cancel_closed_listener():
            nonlocal cancel_on_close
            if cancel_on_close:
                cancel_on_close = False
                task = listening_task.get_task()
                if task is not None and not task.cancelling():
                    listening_task.cancel()

        loop = get_running_loop()
        listening_task.start(message)
        sink.close_callback = lambda: loop.call_soon_threadsafe(cancel_closed_listener)
        if getattr(sink, 'finished', False):
            loop.call_soon(cancel_closed_listener)
        print(f'Voice INFO: recording_start channel={channel_id} user={user_id}')
        return listening_task

    def _stop_failed_recording(self, channel_id, user_id):
        try:
            if self.voice_client.is_recording():
                self.voice_client.stop_recording()
        except Exception as stop_error:
            print(f'Voice ERROR: receiver_stop channel={channel_id} user={user_id} error={type(stop_error).__name__}')

    async def _listen_once(self, message, sink, user_id, channel_id, recording_id, *,
                           listen_while_speaking):
        if not self._in_channel(channel_id):
            return
        recordings = await self._detect(sink, user_id, channel_id)
        detected_at = time.monotonic()
        if not listen_while_speaking:
            recordings = _first_utterance(recordings)
        if not self._in_channel(channel_id):
            return
        pending = [(self.chat.reserve_voice(message, channel_id, recording_id), chunk.wav)
                   for chunk in recordings]
        try:
            for entry, wav in pending:
                if not self._in_channel(channel_id):
                    return
                if entry is None:
                    continue
                filename = f'{recording_id}_{entry.event.sequence}.wav'
                try:
                    await run_blocking(write_wav, filename, wav)
                except OSError as error:
                    raise FatalVoiceError('wav_write', error) from None
                print(f'VAD: Передача в STT через {time.monotonic() - detected_at:.3f} с после определения паузы')
                await self._process_recording(
                    message, filename, entry, sink=None if listen_while_speaking else sink)
        finally:
            for entry, _wav in pending:
                if entry is not None:
                    self.chat.skip_voice(entry, 'interrupted')

    async def _detect(self, sink, user_id, channel_id):
        try:
            pcm, gap = sink.drain(user_id)
        except KeyError:
            pcm, gap = b'', False
        try:
            return await self.session.detect(user_id, pcm, time.monotonic(), channel_id=channel_id, gap=gap)
        except Exception as error:
            raise FatalVoiceError('vad', error) from None

    async def _reset_vad_for_playback(self, stage):
        try:
            await self.session.reset_detector()
        except Exception as error:
            raise FatalVoiceError(stage, error) from None

    async def _play_answer(self, request, answer, event, *, wait=False):
        try:
            await self.music.say(request, answer, wait=wait)
        except Exception as error:
            print(f'Voice ERROR: tts channel={event.channel_id} user={event.author_id} '
                  f'error={type(error).__name__}')

    async def _play_with_receive_paused(self, request, answer, entry, sink):
        sink.set_listening(False)
        cancelled = False
        try:
            await self._reset_vad_for_playback('vad_reset_before_tts')
            try:
                if self._in_channel(entry.event.channel_id) and self.chat.can_play_voice(entry):
                    await self._play_answer(request, answer, entry.event, wait=True)
            except CancelledError:
                cancelled = True
                raise
            finally:
                # On cancellation the listener's after_loop resets VAD.
                if not cancelled:
                    await self._reset_vad_for_playback('vad_reset_after_tts')
        finally:
            sink.set_listening(True)

    async def _process_recording(self, message, filename, entry, *, sink=None):
        channel_id = entry.event.channel_id
        stopping = False
        try:
            if not self._in_channel(channel_id):
                self.chat.skip_voice(entry, 'channel_unavailable')
                return
            start_time = time.monotonic()
            result = await self.session.transcribe(filename, is_active=lambda: self._in_channel(channel_id))
            print(f'STT: Время преобразования голоса в текст: {time.monotonic() - start_time:.3f} с')
            if not self._in_channel(channel_id):
                self.chat.skip_voice(entry, 'channel_unavailable')
                return
            if not result:
                self.chat.skip_voice(entry, 'empty_transcription')
                return
            backend = 'GigaAM' if self.session.fallback else 'Cloudflare'
            print(f'STT ({backend}): {result}')
            request = copy(message)
            request.content = '!' + result
            start_time = time.monotonic()
            answer = await self.chat.answer_voice(entry, result)
            if answer is None:
                return
            print(f'LLM: Время ответа: {time.monotonic() - start_time:.3f} с')
            print(f'LLM: {answer}')
            if self._in_channel(channel_id):
                if sink is None:
                    await self._play_answer(request, answer, entry.event)
                else:
                    await self._play_with_receive_paused(request, answer, entry, sink)
        except SttError as error:
            self.chat.skip_voice(entry, 'stt_error')
            print(f'STT error={error}')
        except LlmError:
            print('LLM: Ответ недоступен')
        except (FatalVoiceError, CancelledError):
            stopping = True
            raise
        finally:
            _remove_wav(filename, channel_id, entry.event.author_id, fatal=not stopping)
