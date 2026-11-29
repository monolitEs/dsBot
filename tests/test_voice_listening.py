"""Playback/receive exclusion against the pinned SDK, without network calls."""
import asyncio
from contextlib import chdir, redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

AVAILABLE = all(importlib.util.find_spec(name) for name in
                ('discord', 'sherpa_onnx', 'gtts'))
if AVAILABLE:
    import discord
    from dsbot.music.player import Music
    from dsbot.music.tts import StreamingTTS
    from dsbot.voice.core import VoiceCommandInterface
    from dsbot.voice.sinks import StreamSink
    from dsbot.voice.vad import VoiceChunk
    from test_voice_receive import voice_client
    from test_voice_session import mock_voice_chat

    class ControlledSource(discord.AudioSource):
        def __init__(self):
            self.ended = threading.Event()
            self.reading = threading.Event()
            self.error = None

        def read(self):
            self.reading.set()
            if self.error:
                raise self.error
            return b'' if self.ended.is_set() else bytes(3840)

        def cleanup(self):
            self.ended.set()


@unittest.skipUnless(AVAILABLE, 'Requires bot runtime dependencies')
class ListeningTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.source = ControlledSource()
        self.enterContext(patch('dsbot.music.player.StreamingTTS', return_value=self.source))
        self.vc = voice_client()
        self.vc.loop = asyncio.get_running_loop()
        self.vc.client.loop = self.vc.loop
        self.vc._connection.ws = SimpleNamespace(speak=AsyncMock())
        self.vc.encoder = Mock()
        self.vc.send_audio_packet = Mock()
        self.guild = object()
        self.music = Music(None, None)
        self.music.guild_voice_client[self.guild] = self.vc
        self.message = SimpleNamespace(guild=self.guild, content='!record',
                                       author=SimpleNamespace(id=42, voice=object()))

    async def asyncTearDown(self):
        player = self.vc._player
        self.vc.stop()
        if player:
            await asyncio.to_thread(player.join, 3)
            self.assertFalse(player.is_alive())

    async def started(self):
        self.assertTrue(await asyncio.to_thread(self.source.reading.wait, 3))

    def pcm(self, sink, payload):
        sender = discord.Object(id=42)
        sink.write(SimpleNamespace(pcm=payload), sender)

    async def test_default_gate_drops_pcm_and_batch_then_accepts_new_speech(self):
        sink = StreamSink()
        # Music keys guild objects; use an identity-hashable replacement.
        self.message.guild = type('Guild', (), {'id': 10})()
        self.music.guild_voice_client[self.message.guild] = self.vc
        session = SimpleNamespace(closed=False, fallback=False,
            reset_detector=AsyncMock(),
            detect=AsyncMock(return_value=[VoiceChunk(b'one', False), VoiceChunk(b'two', False)]),
            transcribe=AsyncMock(return_value='question'))
        chat = mock_voice_chat(return_value='answer')
        interface = VoiceCommandInterface(self.vc, session, chat, self.music)
        with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                patch('discord.ext.tasks.Loop.start'):
            loop = interface.start_listening(self.message, sink, 42)
            self.pcm(sink, b'question')
            pending = asyncio.create_task(loop.coro(self.message))
            await self.started()
            self.pcm(sink, b'must be dropped')
            self.assertEqual(sink.read(42), b'')
            self.assertFalse(pending.done())
            self.assertEqual(session.detect.await_count, 1)
            self.vc.pause()
            self.pcm(sink, b'paused too')
            self.assertEqual(sink.read(42), b'')
            self.assertFalse(pending.done())
            self.vc.resume()
            self.source.ended.set()
            await asyncio.wait_for(pending, 3)
            self.assertFalse(list(Path('.').glob('*.wav')))
            session.transcribe.assert_awaited_once()
            self.assertEqual(session.reset_detector.await_count, 2)
            session.detect.return_value = []
            self.pcm(sink, b'new question')
            await loop.coro(self.message)
            self.assertEqual(session.detect.call_args.args[:2], (42, b'new question'))
            self.assertEqual(session.detect.call_args.kwargs['channel_id'], self.vc.channel.id)
            self.assertFalse(session.detect.call_args.kwargs['gap'])

    async def test_playback_error_keeps_receiver_and_listener_running(self):
        self.message.guild = type('Guild', (), {'id': 10})()
        self.music.guild_voice_client[self.message.guild] = self.vc
        sink = StreamSink()
        session = SimpleNamespace(closed=False, fallback=False, reset_detector=AsyncMock(),
                                  detect=AsyncMock(side_effect=[[VoiceChunk(b'wav', False)], []]),
                                  transcribe=AsyncMock(return_value='question'))
        chat = mock_voice_chat(return_value='answer')
        interface = VoiceCommandInterface(self.vc, session, chat, self.music)
        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory, chdir(directory),
            redirect_stdout(output), patch('discord.ext.tasks.Loop.start'),
            patch.object(self.vc, 'play', side_effect=discord.ClientException('play details')),
        ):
            with patch('threading.Thread.start'):
                self.vc.start_recording(sink, AsyncMock(), None)
            loop = interface.start_listening(self.message, sink, 42)
            with patch.object(loop, 'stop', wraps=loop.stop) as stop:
                await loop.coro(self.message)
                stop.assert_not_called()
            self.assertTrue(self.vc.is_recording())
            self.assertTrue(self.source.ended.is_set())
            self.assertFalse(list(Path('.').glob('*.wav')))
            self.pcm(sink, b'next phrase')
            await loop.coro(self.message)
            self.assertEqual(session.detect.call_args.args[:2], (42, b'next phrase'))
        self.assertIn('tts channel=9 user=42 error=ClientException', output.getvalue())
        self.assertNotIn('play details', output.getvalue())

    async def test_listener_processes_remaining_chunks_after_playback_error(self):
        self.message.guild = SimpleNamespace(id=10)
        chunks = [VoiceChunk(b'limit', False), VoiceChunk(b'tail', True), VoiceChunk(b'next', False)]

        async def transcribe(filename, *, is_active):
            return Path(filename).read_bytes().decode()

        for listen_while_speaking, expected in ((False, ['limit', 'tail']),
                                                (True, ['limit', 'tail', 'next'])):
            with self.subTest(listen_while_speaking=listen_while_speaking):
                sink = StreamSink()
                session = SimpleNamespace(closed=False, fallback=False, reset_detector=AsyncMock(),
                                          detect=AsyncMock(return_value=chunks), transcribe=transcribe)
                music = SimpleNamespace(
                    say=AsyncMock(side_effect=[discord.ClientException('play rejected'), None, None]))
                chat = mock_voice_chat(return_value='answer')
                interface = VoiceCommandInterface(self.vc, session, chat, music)
                with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                        patch('discord.ext.tasks.Loop.start'):
                    loop = interface.start_listening(
                        self.message, sink, 42, listen_while_speaking=listen_while_speaking)
                    await loop.coro(self.message)
                    self.assertFalse(list(Path('.').glob('*.wav')))
                self.assertEqual([call.args[1] for call in chat.answer_voice.await_args_list], expected)
                self.assertEqual(music.say.await_count, len(expected))

    async def test_listener_cancellation_survives_failing_vad_cleanup(self):
        self.message.guild = SimpleNamespace(id=10)
        sink = StreamSink()
        entered = asyncio.Event()

        async def play(*args, **kwargs):
            entered.set()
            await asyncio.Future()

        session = SimpleNamespace(
            closed=False, fallback=False,
            reset_detector=AsyncMock(side_effect=[None, RuntimeError('reset details')]),
            detect=AsyncMock(return_value=[VoiceChunk(b'wav', False)]),
            transcribe=AsyncMock(return_value='question'))
        interface = VoiceCommandInterface(self.vc, session, mock_voice_chat(return_value='answer'),
                                          SimpleNamespace(say=play))
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, chdir(directory), redirect_stdout(output):
            loop = interface.start_listening(self.message, sink, 42)
            task = loop.get_task()
            try:
                await asyncio.wait_for(entered.wait(), 3)
            finally:
                loop.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 3)
            self.assertFalse(list(Path('.').glob('*.wav')))
        self.assertTrue(task.cancelled())
        self.assertEqual([call.kwargs for call in session.reset_detector.await_args_list],
                         [{}, {'release_users': True}])
        self.assertIn('vad_reset channel=9 user=42 error=RuntimeError', output.getvalue())
        self.assertNotIn('reset details', output.getvalue())
        self.pcm(sink, b'restored')
        self.assertEqual(sink.read(42), b'restored')

    async def test_switch_true_restores_nonwaiting_playback_and_retains_pcm(self):
        sink = StreamSink()
        self.message.guild = type('Guild', (), {'id': 10})()
        session = SimpleNamespace(
            closed=False, reset_detector=AsyncMock(),
            detect=AsyncMock(return_value=[VoiceChunk(b'one', False), VoiceChunk(b'two', False)]))
        chat = mock_voice_chat()
        interface = VoiceCommandInterface(self.vc, session, chat, None)

        async def process(message, filename, entry, *, sink):
            self.assertIsNone(sink)
            self.assertEqual(chat.reserve_voice.call_count, 2)
            await self.music.say(self.message, 'answer')
            Path(filename).unlink()

        # Only the first WAV starts playback; verify that the second is still processed.
        self.music.guild_voice_client[self.message.guild] = self.vc
        with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                patch('discord.ext.tasks.Loop.start'), \
                patch.object(interface, '_process_recording', side_effect=process) as handle:
            loop = interface.start_listening(self.message, sink, 42, listen_while_speaking=True)
            await asyncio.wait_for(loop.coro(self.message), 3)
            self.assertEqual(handle.await_count, 2)
            await self.started()
            self.pcm(sink, b'retained')
            self.assertEqual(sink.read(42), b'retained')
            session.reset_detector.assert_not_awaited()

    async def test_cancel_paused_tts_keeps_receive_reader_and_stops_own_player(self):
        reader = Mock()
        self.vc._reader = reader
        pending = asyncio.create_task(self.music.say(self.message, 'answer', wait=True))
        await self.started()
        player = self.vc._player
        self.vc.pause()
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(pending, 3)
        await asyncio.to_thread(player.join, 3)
        self.assertFalse(player.is_alive())
        self.assertTrue(self.source.ended.is_set())
        reader.stop.assert_not_called()

    async def test_sdk_stop_disconnect_and_playback_error_finish_wait(self):
        for ending in ('stop', 'disconnect', 'error', 'nonwaiting_error'):
            with self.subTest(ending=ending):
                self.source = ControlledSource()
                output = io.StringIO()
                with patch('dsbot.music.player.StreamingTTS', return_value=self.source), redirect_stdout(output):
                    pending = asyncio.create_task(
                        self.music.say(self.message, 'answer', wait=ending != 'nonwaiting_error'))
                    await self.started()
                    player = self.vc._player
                    if ending == 'stop':
                        self.vc.stop()
                    elif ending == 'disconnect':
                        self.vc._connection.disconnect = AsyncMock()
                        with patch.object(self.vc, 'cleanup'):
                            await self.vc.disconnect()
                    else:
                        self.source.error = RuntimeError('fake player error')
                    await asyncio.wait_for(pending, 3)
                    await asyncio.to_thread(player.join, 3)
                    self.assertFalse(player.is_alive())
                if ending in ('error', 'nonwaiting_error'):
                    self.assertIn('Voice ERROR: tts_playback channel=9 user=42 error=RuntimeError',
                                  output.getvalue())
                    self.assertNotIn('fake player error', output.getvalue())

    async def test_tts_producer_errors_keep_playback_context(self):
        for failure in ('gtts', 'ffmpeg'):
            with self.subTest(failure=failure):
                output = io.StringIO()
                with (
                    redirect_stdout(output),
                    patch('dsbot.music.player.StreamingTTS', wraps=StreamingTTS) as factory,
                    patch('dsbot.music.tts.gTTS') as gtts,
                    patch('dsbot.music.tts.subprocess.Popen', side_effect=OSError('ffmpeg details')),
                ):
                    if failure == 'gtts':
                        gtts.side_effect = RuntimeError('gtts details')
                    else:
                        gtts.return_value.stream.return_value = (chunk for chunk in [b'mp3'])
                    await asyncio.wait_for(self.music.say(self.message, 'answer', wait=True), 3)
                expected = 'RuntimeError' if failure == 'gtts' else 'OSError'
                self.assertIn(f'Voice ERROR: tts_source channel=9 user=42 error={expected}', output.getvalue())
                self.assertNotIn('details', output.getvalue())
                self.assertEqual(factory.call_count, 1)

    async def test_core_restores_sink_after_play_failure_and_cancellation(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                sink = StreamSink()
                self.pcm(sink, b'before')
                entered = asyncio.Event()

                async def fail(*args, **kwargs):
                    self.assertEqual(sink.read(42), b'')
                    self.pcm(sink, b'during')
                    entered.set()
                    if cancel:
                        await asyncio.Future()
                    raise RuntimeError('play rejected')

                session = SimpleNamespace(closed=False, fallback=False,
                    reset_detector=AsyncMock(), transcribe=AsyncMock(return_value='question'))
                chat = mock_voice_chat(return_value='answer')
                interface = VoiceCommandInterface(self.vc, session, chat, SimpleNamespace(say=fail))
                with tempfile.TemporaryDirectory() as directory:
                    filename = Path(directory) / 'phrase.wav'
                    filename.touch()
                    pending = asyncio.create_task(interface._process_recording(
                        self.message, str(filename), chat.reserve_voice(), sink=sink))
                    await asyncio.wait_for(entered.wait(), 3)
                    if cancel:
                        pending.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await pending
                    else:
                        await pending
                    self.assertFalse(filename.exists())
                self.assertEqual(sink.read(42), b'')
                self.pcm(sink, b'after')
                self.assertEqual(sink.read(42), b'after')
                self.assertEqual(session.reset_detector.await_count, 1 if cancel else 2)


@unittest.skipUnless(AVAILABLE, 'Requires bot runtime dependencies')
class SinkGateTests(unittest.TestCase):
    def test_gate_is_atomic_with_writer_and_does_not_affect_other_sink(self):
        sink, other = StreamSink(), StreamSink()
        sender = discord.Object(id=42)
        stop = threading.Event()
        writing = threading.Event()

        def write():
            while not stop.is_set():
                sink.write(SimpleNamespace(pcm=b'old'), sender)
                writing.set()

        thread = threading.Thread(target=write)
        thread.start()
        try:
            self.assertTrue(writing.wait(3))
            sink.set_listening(False)
            self.assertEqual(sink.read(42), b'')
            other.write(SimpleNamespace(pcm=b'other guild'), sender)
            self.assertEqual(other.read(42), b'other guild')
        finally:
            stop.set()
            thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(sink.read(42), b'')
        sink.set_listening(True)
        sink.write(SimpleNamespace(pcm=b'new'), sender)
        self.assertEqual(sink.read(42), b'new')
        sink.cleanup()
        sink.set_listening(True)
        sink.write(SimpleNamespace(pcm=b'late'), sender)
        self.assertEqual(sink.audio_data, {})
