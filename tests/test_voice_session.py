"""Voice orchestration tests; Pycord/pydub/Silero tests run in the bot image."""
import asyncio
from contextlib import chdir, redirect_stderr, redirect_stdout
import importlib.util
import io
from itertools import count
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, AsyncMock, Mock, call, patch
from test_voice_receive import voice_client

AVAILABLE = all(importlib.util.find_spec(name) for name in ['discord', 'pydub', 'sherpa_onnx'])
if AVAILABLE:
    from dsbot import bot as app
    from dsbot.chat.service import Chat
    from dsbot.music.player import Music
    from dsbot.voice.core import VoiceCommandInterface, write_wav
    from dsbot.voice.stt import VoiceSession
    from dsbot.voice.sinks import StreamSink
    from dsbot.voice.transcription import QuotaExceeded, SerializedTranscriber, SttError, run_blocking
    from dsbot.voice.vad import VoiceChunk


def mock_voice_chat(**answer_options):
    sequence = count(1)

    def reserve(_message=None, channel_id=9, _session_id=None):
        author_id = getattr(getattr(_message, 'author', None), 'id', 7)
        return SimpleNamespace(event=SimpleNamespace(
            sequence=next(sequence), channel_id=channel_id, author_id=author_id))

    return SimpleNamespace(reserve_voice=Mock(side_effect=reserve), skip_voice=Mock(),
                           answer_voice=AsyncMock(**answer_options), can_play_voice=Mock(return_value=True))


@unittest.skipUnless(AVAILABLE, 'Requires bot runtime dependencies')
class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_clear_during_detector_reset_skips_old_tts_and_allows_new_reply(self):
        from test_chat import message

        vc = voice_client()
        request = message(42, '', channel=vc.channel.id)
        with patch('dsbot.chat.service.DeepseekConfig') as config:
            chat = Chat()
        config.return_value.send_message = AsyncMock(return_value='answer')
        chat.trim_history = Mock(side_effect=lambda messages, _budget: messages)
        entered, release = asyncio.Event(), asyncio.Event()

        async def reset_detector():
            entered.set()
            await release.wait()

        session = self.make_session()
        session.transcribe = AsyncMock(return_value='question')
        session.reset_detector = AsyncMock(side_effect=reset_detector)
        music = SimpleNamespace(say=AsyncMock())
        sink = SimpleNamespace(set_listening=Mock())
        interface = VoiceCommandInterface(vc, session, chat, music)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'phrase.wav'
            path.touch()
            entry = chat.reserve_voice(request, vc.channel.id, 'recording')
            pending = asyncio.create_task(interface._process_recording(
                request, str(path), entry, sink=sink))
            await asyncio.wait_for(entered.wait(), 2)
            chat.stopmessage(request)
            release.set()
            await pending
            music.say.assert_not_called()
            self.assertFalse(path.exists())
            self.assertEqual(sink.set_listening.call_args_list, [call(False), call(True)])

            path.touch()
            entry = chat.reserve_voice(request, vc.channel.id, 'recording')
            await interface._process_recording(request, str(path), entry, sink=sink)
            music.say.assert_awaited_once()

    async def test_disconnect_during_llm_skips_tts_and_removes_wav(self):
        session = self.make_session()
        session.transcribe = AsyncMock(return_value='question')
        entered, release = asyncio.Event(), asyncio.Event()

        async def answer(_entry, _text):
            entered.set()
            await release.wait()
            return 'late answer'

        chat = mock_voice_chat(side_effect=answer)
        music = SimpleNamespace(say=AsyncMock())
        interface = VoiceCommandInterface(voice_client(), session, chat, music)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'phrase.wav'
            path.touch()
            pending = asyncio.create_task(interface._process_recording(
                SimpleNamespace(), str(path), chat.reserve_voice()))
            await asyncio.wait_for(entered.wait(), 2)
            session.closed = True
            release.set()
            await pending
            self.assertFalse(path.exists())
        music.say.assert_not_called()

    async def test_move_during_llm_does_not_play_in_new_channel(self):
        session = self.make_session()
        session.transcribe = AsyncMock(return_value='question')
        vc = voice_client()

        async def answer(_entry, _text):
            vc.channel = SimpleNamespace(id=99)
            return 'answer from original channel'

        chat = mock_voice_chat(side_effect=answer)
        music = SimpleNamespace(say=AsyncMock())
        interface = VoiceCommandInterface(vc, session, chat, music)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'phrase.wav'
            path.touch()
            await interface._process_recording(SimpleNamespace(), str(path), chat.reserve_voice())
            self.assertFalse(path.exists())
        chat.answer_voice.assert_awaited_once()
        music.say.assert_not_called()

    async def test_llm_failure_does_not_terminate_voice_processing(self):
        from dsbot.chat.deepseek import LlmError
        session = self.make_session()
        session.transcribe = AsyncMock(return_value='question')
        chat = mock_voice_chat(side_effect=[LlmError('unavailable'), None, 'answer'])
        music = SimpleNamespace(say=AsyncMock())
        interface = VoiceCommandInterface(voice_client(), session, chat, music)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'phrase.wav'
            path.touch()
            await interface._process_recording(SimpleNamespace(), str(path), chat.reserve_voice())
            self.assertFalse(path.exists())
            music.say.assert_not_called()
            path.touch()
            await interface._process_recording(SimpleNamespace(), str(path), chat.reserve_voice())
            self.assertFalse(path.exists())
            music.say.assert_not_called()
            path.touch()
            await interface._process_recording(SimpleNamespace(), str(path), chat.reserve_voice())
            self.assertFalse(path.exists())
        music.say.assert_awaited_once()

    async def test_idle_listener_logs_only_lifecycle(self):
        session = self.make_session()
        session.detect = AsyncMock(return_value=[])
        message = SimpleNamespace(guild=SimpleNamespace(id=10))
        sink = SimpleNamespace(drain=Mock(side_effect=[KeyError(), (b'', False), (b'\0' * 1920, False)]))
        interface = VoiceCommandInterface(voice_client(), session, None, None)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                patch('discord.ext.tasks.Loop.start'), redirect_stdout(output):
            loop = interface.start_listening(message, sink, 7)
            for _ in range(3):
                await loop.coro(message)
            await loop._after_loop()
            await session.close()
            await session.close()
        self.assertEqual(output.getvalue().splitlines(), [
            'Voice INFO: recording_start channel=9 user=7',
            'Voice INFO: recording_stop channel=9 user=7',
        ])
        self.assertEqual(session.detect.await_count, 3)

    def make_session(self):
        cloud = SimpleNamespace(start=AsyncMock(), transcribe=AsyncMock(return_value='cloud'), close=AsyncMock())
        local = SimpleNamespace(start=AsyncMock(), transcribe=AsyncMock(return_value='local'), close=AsyncMock())
        return VoiceSession(cloud, local)

    async def test_load_on_start_only_and_cleanup_on_exit(self):
        session = self.make_session()
        with patch('dsbot.voice.stt.SpeechDetector', return_value=object()) as model:
            session.local.start.assert_not_called()
            await asyncio.gather(session.start(), session.start())
            model.assert_called_once()
            session.local.start.assert_awaited_once()
        await session.close()
        self.assertTrue(session.closed)
        self.assertEqual(session.detectors, {})
        session.local.close.assert_awaited_once()
        with self.assertRaises(SttError):
            await session.start()

    async def test_exact_quota_replays_same_wav_locally_for_rest_of_session(self):
        session = self.make_session()
        session.cloud.transcribe.side_effect = QuotaExceeded('quota')
        with patch('dsbot.voice.stt._prepare_wav', return_value=b'normalized-wav'):
            self.assertEqual(await session.transcribe('phrase.wav'), 'local')
            self.assertEqual(await session.transcribe('next.wav'), 'local')
        session.cloud.transcribe.assert_awaited_once_with(b'normalized-wav', is_active=None)
        self.assertEqual(session.local.transcribe.await_count, 2)
        session.local.transcribe.assert_awaited_with(b'normalized-wav', is_active=None)
        self.assertFalse(self.make_session().fallback)

    async def test_other_errors_do_not_switch_backend(self):
        session = self.make_session()
        session.cloud.transcribe.side_effect = SttError('Cloudflare HTTP 403')
        with patch('dsbot.voice.stt._prepare_wav', return_value=b'normalized-wav'):
            with self.assertRaises(SttError):
                await session.transcribe('phrase.wav')
        session.local.transcribe.assert_not_called()
        self.assertFalse(session.fallback)

    async def test_stopped_reader_skips_queued_provider_call(self):
        class Backend(SerializedTranscriber):
            def __init__(self, recognize):
                super().__init__()
                self.recognize = recognize

            def _transcribe(self, wav):
                return self.recognize(wav)

        for mode in ('cloud', 'local', 'quota fallback'):
            with self.subTest(mode=mode):
                cloud = Mock(return_value='cloud')
                local = Mock(return_value='local')
                if mode == 'quota fallback':
                    cloud.side_effect = QuotaExceeded('quota')
                session = VoiceSession(Backend(cloud), Backend(local))
                await session.cloud.start()
                await session.local.start()
                session.fallback = mode == 'local'
                client = voice_client()
                with patch('threading.Thread.start'):
                    client.start_recording(StreamSink())

                async def schedule(operation, *args):
                    if mode != 'quota fallback' or cloud.called:
                        client.stop_recording()
                    return await run_blocking(operation, *args)

                try:
                    with (
                        patch('dsbot.voice.stt._prepare_wav', return_value=b'normalized-wav'),
                        patch('dsbot.voice.transcription.run_blocking', side_effect=schedule),
                    ):
                        self.assertEqual(await session.transcribe(
                            'phrase.wav', is_active=client.is_recording), '')
                    self.assertFalse(client.is_recording())
                    if mode == 'quota fallback':
                        cloud.assert_called_once_with(b'normalized-wav')
                    else:
                        cloud.assert_not_called()
                    local.assert_not_called()
                finally:
                    client.stop_recording()
                    await session.close()

    async def test_slow_stt_does_not_block_independent_vad_or_gap_reset(self):
        session = self.make_session()
        entered, release = asyncio.Event(), asyncio.Event()
        first, second = Mock(), Mock()

        async def transcribe(_wav, *, is_active):
            entered.set()
            await release.wait()
            return 'cloud'

        session.cloud.transcribe.side_effect = transcribe
        with (
            patch('dsbot.voice.stt.SpeechDetector', side_effect=[first, second]),
            patch('dsbot.voice.stt._prepare_wav', return_value=b'normalized-wav'),
        ):
            await session.start()
            pending = asyncio.create_task(session.transcribe('phrase.wav'))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                self.assertEqual(await session.detect(7, b'', 0), [])
                await asyncio.wait_for(session.detect(7, b'first', 1, channel_id=9), 2)
                await asyncio.wait_for(session.detect(8, b'second', 2, channel_id=9), 2)
                await asyncio.wait_for(session.detect(7, b'after gap', 3, channel_id=9, gap=True), 2)
                self.assertFalse(pending.done())
            finally:
                release.set()
                await pending
        self.assertEqual(first.mock_calls, [
            call.feed(b'first', 1, 7, 9), call.reset(), call.feed(b'after gap', 3, 7, 9),
        ])
        second.feed.assert_called_once_with(b'second', 2, 8, 9)
        second.reset.assert_not_called()
        await session.reset_detector(release_users=True)
        self.assertEqual(session.detectors, {None: first})
        await session.close()

    async def test_fatal_voice_errors_stop_real_receiver_and_allow_new_recording(self):
        from test_transcription import wav_bytes

        remove = os.remove
        damaged_format = bytearray(wav_bytes())
        damaged_format[22:24] = (2).to_bytes(2, 'little')  # WAV channel count.
        odd_data_size = bytearray(wav_bytes())
        odd_data_size[40:44] = (321).to_bytes(4, 'little')
        wrong_bits = bytearray(wav_bytes())
        wrong_bits[34:36] = (12).to_bytes(2, 'little')
        wrong_block_align = bytearray(wav_bytes())
        wrong_block_align[32:34] = (4).to_bytes(2, 'little')
        wrong_byte_rate = bytearray(wav_bytes())
        wrong_byte_rate[28:32] = (64000).to_bytes(4, 'little')
        short_riff = bytearray(wav_bytes())
        short_riff[4:8] = (36).to_bytes(4, 'little')  # RIFF ends at the start of PCM.

        def insert_second_format(second_wav):
            wav = wav_bytes()
            body = wav[8:36] + second_wav[12:36] + wav[36:]
            return wav[:4] + len(body).to_bytes(4, 'little') + body

        def fail_write(filename, _data):
            Path(filename).write_bytes(b'partial')
            raise OSError('fake-secret')

        cases = [('vad', RuntimeError('fake-secret'), 'RuntimeError', ()),
                 ('wav_write', [VoiceChunk(b'wav', False)], 'OSError', ()),
                 ('wav_read', [VoiceChunk(b'wav', False)], 'PermissionError', ()),
                 ('wav_truncated', [VoiceChunk(wav_bytes()[:-5], False)], 'Error', ()),
                 ('wav_short_riff', [VoiceChunk(bytes(short_riff), False)], 'RuntimeError', ()),
                 ('wav_format', [VoiceChunk(bytes(damaged_format), False)], 'Error', ()),
                 ('wav_partial_frame', [VoiceChunk(bytes(odd_data_size), False)], 'Error', ()),
                 ('wav_bits', [VoiceChunk(bytes(wrong_bits), False)], 'Error', ()),
                 ('wav_block_align', [VoiceChunk(bytes(wrong_block_align), False)], 'Error', ()),
                 ('wav_byte_rate', [VoiceChunk(bytes(wrong_byte_rate), False)], 'Error', ()),
                 ('wav_duplicate_fmt', [VoiceChunk(insert_second_format(wav_bytes()), False)], 'Error', ()),
                 ('wav_invalid_second_fmt', [VoiceChunk(insert_second_format(wrong_byte_rate), False)], 'Error', ()),
                 ('vad_reset_before_tts', [VoiceChunk(b'wav', False)], 'RuntimeError', ('vad_reset_before_tts',)),
                 ('vad_reset_after_tts', [VoiceChunk(b'wav', False)], 'RuntimeError',
                  ('vad_reset_before_tts', 'vad_reset_after_tts')),
                 ('wav_cleanup', [VoiceChunk(b'wav', False)], 'PermissionError', ())]
        for stage, detection, error_type, playback_resets in cases:
            with self.subTest(stage=stage):
                session = self.make_session()
                session.detect = AsyncMock(side_effect=[detection, [VoiceChunk(b'another WAV', False)]])
                wav_read_cases = ('wav_read', 'wav_truncated', 'wav_short_riff', 'wav_format', 'wav_partial_frame',
                                  'wav_bits', 'wav_block_align', 'wav_byte_rate', 'wav_duplicate_fmt',
                                  'wav_invalid_second_fmt')
                if stage not in wav_read_cases:
                    session.transcribe = AsyncMock(return_value='question')
                reset_stages = iter(playback_resets)

                async def reset_detector(*, release_users=False, prepare_recording=False):
                    if not (release_users or prepare_recording) and next(reset_stages, None) == stage:
                        raise RuntimeError('fake-secret')

                fail_cleanup_once = stage in ('vad_reset_before_tts', 'wav_read')
                deny_cleanup = stage == 'wav_cleanup'

                def remove_wav(filename):
                    nonlocal fail_cleanup_once
                    if filename.endswith('.wav') and (fail_cleanup_once or deny_cleanup):
                        fail_cleanup_once = False
                        raise PermissionError('fake-secret')
                    remove(filename)

                session.reset_detector = AsyncMock(side_effect=reset_detector)
                client = voice_client()
                message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=7),
                                          reply=AsyncMock())
                stdout, stderr = io.StringIO(), io.StringIO()
                chat = mock_voice_chat(return_value='answer')
                music = SimpleNamespace(join=AsyncMock(return_value=client), say=AsyncMock())
                with (
                    tempfile.TemporaryDirectory() as directory, chdir(directory),
                    redirect_stdout(stdout), redirect_stderr(stderr),
                    patch.object(app, 'music', music),
                    patch.object(app, 'chat', chat),
                    patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
                    patch('dsbot.voice.core.write_wav', side_effect=fail_write if stage == 'wav_write' else write_wav),
                    patch('dsbot.voice.core.os.remove', side_effect=remove_wav) as delete,
                    patch('dsbot.voice.stt.open', side_effect=PermissionError('fake-secret'), create=True)
                    if stage == 'wav_read' else patch('dsbot.voice.stt.open', wraps=open, create=True),
                ):
                    try:
                        with patch('threading.Thread.start'):
                            await app.start_recording(message)
                        failed_sink = client._reader.sink
                        self.assertTrue(client.is_recording())
                        await asyncio.wait_for(session.listener.get_task(), 2)
                        self.assertFalse(client.is_recording())
                        self.assertTrue(failed_sink.finished)
                        if stage in wav_read_cases:
                            session.cloud.transcribe.assert_not_awaited()
                            session.local.transcribe.assert_not_awaited()
                        self.assertEqual(len(list(Path('.').glob('*.wav'))), int(stage == 'wav_cleanup'))
                        session.detect.assert_awaited_once()
                        if stage == 'wav_cleanup':
                            self.assertEqual(delete.call_count, 2)
                            for _ in range(2):
                                await app.start_recording(message)
                                self.assertFalse(client.is_recording())
                                self.assertEqual(len(list(Path('.').glob('*.wav'))), 1)
                                session.detect.assert_awaited_once()
                            self.assertEqual(message.reply.await_count, 2)
                            message.reply.reset_mock()
                            deny_cleanup = False
                            other_guild = Path(f'11_7_{"a" * 32}_1.wav')
                            sample = Path('10_user_sample.wav')
                            other_guild.touch()
                            sample.touch()
                        session.detect.side_effect = None
                        session.detect.return_value = []
                        with patch('threading.Thread.start'):
                            await app.start_recording(message)
                        self.assertTrue(client.is_recording())
                        self.assertIsNot(client._reader.sink, failed_sink)
                        if stage == 'wav_cleanup':
                            self.assertEqual(set(Path('.').glob('*.wav')), {other_guild, sample})
                        message.reply.assert_not_awaited()
                    finally:
                        client.stop()
                        await session.close()
                logged_stage = 'wav_read' if stage in wav_read_cases else stage
                self.assertIn(f'Voice ERROR: {logged_stage} error={error_type} channel=9 user=7', stdout.getvalue())
                self.assertNotIn('fake-secret', stdout.getvalue() + stderr.getvalue())
                self.assertEqual(stderr.getvalue(), '')
                self.assertEqual(music.say.await_count, int(stage in ('vad_reset_after_tts', 'wav_cleanup')))
                if stage in ('vad_reset_before_tts', 'wav_read'):
                    self.assertIn('wav_cleanup channel=9 user=7 error=PermissionError', stdout.getvalue())
                if stage == 'wav_write':
                    chat.skip_voice.assert_called_once()
                    self.assertEqual(chat.skip_voice.call_args.args[1], 'interrupted')

    async def test_failed_start_rolls_back_models(self):
        session = self.make_session()
        with patch('dsbot.voice.stt.SpeechDetector', side_effect=RuntimeError('missing model')):
            with self.assertRaises(RuntimeError):
                await session.start()
        session.local.close.assert_awaited_once()
        session.cloud.close.assert_awaited_once()

    async def test_receiver_end_cancels_listener_and_logs_the_original_reader(self):
        for stop_mode in ('recording only', 'playing', 'direct reader stop'):
            with self.subTest(stop_mode=stop_mode):
                client = voice_client()
                client.guild.id = 10
                session = self.make_session()
                warm_detector = Mock()
                session.detectors[None] = warm_detector
                await asyncio.to_thread(lambda: None)
                entered = asyncio.Event()

                async def detect(*args, **kwargs):
                    entered.set()
                    await asyncio.Future()

                session.detect = AsyncMock(side_effect=detect)
                message = SimpleNamespace(guild=client.guild, author=SimpleNamespace(id=7))
                music = Music(SimpleNamespace(voice_clients=[client]), None)
                output = io.StringIO()
                with (
                    redirect_stdout(output),
                    patch.object(music, 'join', AsyncMock(return_value=client)),
                    patch.object(app, 'music', music),
                    patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
                ):
                    try:
                        with patch('threading.Thread.start'):
                            await app.start_recording(message)
                        await asyncio.wait_for(entered.wait(), 2)
                        reader = client._reader
                        pending = session.listener.get_task()
                        if stop_mode == 'direct reader stop':
                            reader.error = RuntimeError('fake-secret')
                            router = reader.packet_router
                            with patch.object(router, '_do_run', side_effect=router._end_thread.wait):
                                router.start()
                                await asyncio.to_thread(reader.stop)
                            self.assertFalse(router.is_alive())
                        else:
                            if stop_mode == 'playing':
                                client._player = Mock()
                            music.stop(message)
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(pending, 2)
                        session.detect.assert_awaited_once()
                        self.assertTrue(reader.sink.finished)
                        self.assertEqual(warm_detector.reset.call_count, 2)
                    finally:
                        client.stop()
                        await session.close()
                self.assertIn('Voice INFO: recording_stop channel=9 user=7', output.getvalue())
                self.assertNotIn('fake-secret', output.getvalue())
                if stop_mode == 'direct reader stop':
                    self.assertIn('Voice ERROR: receive channel=9 user=7 error=RuntimeError', output.getvalue())

    async def test_stop_during_wav_io_prevents_provider_call_and_removes_file(self):
        from dsbot.voice.sinks import StreamSink
        from test_transcription import wav_bytes

        wav = wav_bytes()
        for during_write in (True, False):
            with self.subTest(during_write=during_write):
                loop = asyncio.get_running_loop()
                io_entered, release_io = asyncio.Event(), threading.Event()
                stop_entered, release_stop = asyncio.Event(), threading.Event()
                session = self.make_session()
                session.detect = AsyncMock(return_value=[VoiceChunk(wav, False)])
                client = voice_client()
                sink = StreamSink()
                chat = mock_voice_chat()
                message = SimpleNamespace(guild=SimpleNamespace(id=10))
                interface = VoiceCommandInterface(client, session, chat, None)
                cleanup = sink.cleanup

                def block_io(filename, *args):
                    loop.call_soon_threadsafe(io_entered.set)
                    if not release_io.wait(3):
                        raise RuntimeError('test WAV I/O timeout')
                    if during_write:
                        write_wav(filename, *args)
                    return wav

                def block_cleanup():
                    loop.call_soon_threadsafe(stop_entered.set)
                    try:
                        if not release_stop.wait(3):
                            raise RuntimeError('test reader stop timeout')
                    finally:
                        cleanup()

                io_target = 'dsbot.voice.core.write_wav' if during_write else 'dsbot.voice.stt._prepare_wav'
                with (
                    tempfile.TemporaryDirectory() as directory, chdir(directory),
                    patch('discord.ext.tasks.Loop.start'),
                    patch(io_target, side_effect=block_io),
                    patch.object(sink, 'cleanup', side_effect=block_cleanup),
                ):
                    with patch('threading.Thread.start'):
                        client.start_recording(sink)
                    listener = interface.start_listening(message, sink, 7)
                    pending = asyncio.create_task(listener.coro(message))
                    stopping = None
                    try:
                        await asyncio.wait_for(io_entered.wait(), 2)
                        stopping = asyncio.create_task(asyncio.to_thread(client.stop_recording))
                        await asyncio.wait_for(stop_entered.wait(), 2)
                        self.assertFalse(client.is_recording())
                        self.assertFalse(sink.finished)
                        release_io.set()
                        await asyncio.wait_for(pending, 2)
                        session.cloud.transcribe.assert_not_awaited()
                        session.local.transcribe.assert_not_awaited()
                        chat.answer_voice.assert_not_awaited()
                        self.assertFalse(list(Path('.').glob('*.wav')))
                    finally:
                        release_io.set()
                        release_stop.set()
                        await asyncio.gather(pending, *([stopping] if stopping else []), return_exceptions=True)
                        if stopping is None:
                            client.stop_recording()

    async def test_first_record_reports_vad_construction_failure(self):
        session = self.make_session()
        client = voice_client()
        message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=7),
                                  reply=AsyncMock())
        output = io.StringIO()
        with (
            redirect_stdout(output),
            patch.dict(app.voice_sessions, {10: session}),
            patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))),
            patch('dsbot.voice.stt.SpeechDetector', side_effect=SttError('missing model details')),
        ):
            await app.start_recording(message)
            self.assertNotIn(10, app.voice_sessions)
        self.assertFalse(client.is_recording())
        message.reply.assert_awaited_once()
        self.assertIn('Voice ERROR: vad_start guild=10 channel=9 user=7 error=SttError',
                      output.getvalue())
        self.assertNotIn('missing model details', output.getvalue())

    async def test_failed_reset_discards_detector_before_starting_pycord_receiver(self):
        session = self.make_session()
        broken = Mock()
        broken.reset.side_effect = RuntimeError('reset details')
        session.detectors[None] = broken
        client = voice_client()
        message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=7),
                                  reply=AsyncMock())
        output = io.StringIO()
        replacement = Mock()
        with (
            redirect_stdout(output),
            patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))),
            patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
            patch('dsbot.voice.stt.SpeechDetector',
                  side_effect=[RuntimeError('constructor details'), replacement]) as detector_factory,
            patch('dsbot.voice.core.VoiceCommandInterface.start_listening') as listen,
        ):
            await app.start_recording(message)
            message.reply.assert_awaited_once()
            self.assertFalse(client.is_recording())
            self.assertEqual(session.detectors, {})
            listen.assert_not_called()
            detector_factory.assert_not_called()
            await app.start_recording(message)
            self.assertEqual(message.reply.await_count, 2)
            self.assertFalse(client.is_recording())
            self.assertEqual(session.detectors, {})
            listen.assert_not_called()
            with patch('threading.Thread.start'):
                await app.start_recording(message)
            try:
                self.assertTrue(client.is_recording())
                listen.assert_called_once()
                broken.reset.assert_called_once()
                self.assertEqual(detector_factory.call_count, 2)
                self.assertEqual(session.detectors, {None: replacement})
            finally:
                client.stop()
        self.assertIn('Voice ERROR: vad_reset_start guild=10 channel=9 user=7 error=RuntimeError',
                      output.getvalue())
        self.assertNotIn('reset details', output.getvalue())
        self.assertNotIn('constructor details', output.getvalue())

    async def test_restart_during_cleanup_does_not_keep_previous_author_detectors(self):
        session = self.make_session()
        entered, release = threading.Event(), threading.Event()
        warm, other, replacement = Mock(), Mock(), Mock()

        def reset():
            entered.set()
            if not release.wait(5):
                raise RuntimeError('test timeout')

        warm.reset.side_effect = reset
        session.detectors.update({7: warm, 8: other})
        cleanup = asyncio.create_task(session.reset_detector(release_users=True))
        session.listener = SimpleNamespace(cancel=cleanup.cancel, get_task=lambda: cleanup)
        client = voice_client()
        message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=9),
                                  reply=AsyncMock())
        with (
            patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))),
            patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
            patch('dsbot.voice.stt.SpeechDetector', return_value=replacement),
            patch('dsbot.voice.core.VoiceCommandInterface.start_listening') as listen,
        ):
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                with patch('threading.Thread.start'):
                    restart = asyncio.create_task(app.start_recording(message))
                    await asyncio.sleep(0)
                    self.assertFalse(client.is_recording())
                    release.set()
                    await asyncio.wait_for(restart, 2)
                self.assertTrue(client.is_recording())
                self.assertTrue(cleanup.cancelled())
                self.assertEqual(session.detectors, {None: replacement})
                listen.assert_called_once()
                other.reset.assert_not_called()
            finally:
                release.set()
                await asyncio.gather(cleanup, return_exceptions=True)
                client.stop()

    async def test_record_stop_keeps_models_and_exit_releases_them(self):
        session = self.make_session()
        session.detectors[None] = object()
        pending = asyncio.create_task(asyncio.sleep(10))
        session.listener = SimpleNamespace(cancel=pending.cancel, get_task=lambda: pending)
        await session.stop()
        self.assertTrue(pending.cancelled())
        self.assertIn(None, session.detectors)
        session.local.close.assert_not_called()
        await session.close()
        self.assertEqual(session.detectors, {})

    async def test_no_late_chat_or_tts_after_disconnect(self):
        session = self.make_session()
        session.detect = AsyncMock(return_value=[VoiceChunk(b'fake-wav', False)])
        entered, finish = asyncio.Event(), asyncio.Event()
        async def transcribe(filename, *, is_active):
            entered.set()
            await finish.wait()
            return 'late words'
        session.transcribe = transcribe
        chat = mock_voice_chat(return_value='answer')
        music = SimpleNamespace(say=AsyncMock())
        message = SimpleNamespace(guild=SimpleNamespace(id=10), content='!record')
        interface = VoiceCommandInterface(voice_client(), session, chat, music)
        sink = SimpleNamespace(drain=Mock(return_value=(b'', False)))
        with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                patch('discord.ext.tasks.Loop.start'):
            loop = interface.start_listening(message, sink, 7)
            pending = asyncio.create_task(loop.coro(message))
            await asyncio.wait_for(entered.wait(), 2)
            session.closed = True
            finish.set()
            await pending
            self.assertFalse(list(Path('.').glob('*.wav')))
        chat.answer_voice.assert_not_called()
        music.say.assert_not_called()
        self.assertEqual(message.content, '!record')


    async def test_exit_waits_for_actual_http_thread_before_freeing_models(self):
        from dsbot.voice.cloudflare_stt import CloudflareTranscriber
        from test_transcription import wav_bytes
        session = self.make_session()
        session.cloud = CloudflareTranscriber('a' * 32, 'fake-key')
        await session.cloud.start()
        entered, finish = threading.Event(), threading.Event()

        def respond(*args, **kwargs):
            entered.set()
            if not finish.wait(5):
                raise RuntimeError('test timeout')
            return io.BytesIO(b'{"success":true,"result":{"text":"late"}}')

        with patch('dsbot.voice.stt._prepare_wav', return_value=wav_bytes()), \
                patch('urllib.request.urlopen', side_effect=respond):
            pending = asyncio.create_task(session.transcribe('phrase.wav'))
            session.listener = SimpleNamespace(cancel=pending.cancel, get_task=lambda: pending)
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                closing = asyncio.create_task(session.close())
                await asyncio.sleep(0.02)
                self.assertTrue(session.closed)
                self.assertFalse(closing.done())
                session.local.close.assert_not_called()
            finally:
                finish.set()
            await closing
        self.assertTrue(pending.cancelled())
        session.local.close.assert_awaited_once()

    async def test_close_drains_vad_thread_before_reset_and_unload(self):
        session = self.make_session()
        entered, finish = threading.Event(), threading.Event()

        def infer(*args):
            entered.set()
            if not finish.wait(5):
                raise RuntimeError('VAD test timed out')
            return []

        detector = Mock()
        detector.feed.side_effect = infer
        session.detectors[7] = detector
        pending = asyncio.create_task(session.detect(7, b'pcm', 0))
        session.listener = SimpleNamespace(cancel=pending.cancel, get_task=lambda: pending)
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            closing = asyncio.create_task(session.close())
            await asyncio.sleep(0.02)
            self.assertFalse(closing.done())
            self.assertIs(session.detectors[7], detector)
            session.local.close.assert_not_called()
        finally:
            finish.set()
        await closing
        self.assertTrue(pending.cancelled())
        self.assertEqual(session.detectors, {})

    async def test_pcm_to_cloud_text_then_chat_and_speech_without_changing_message(self):
        from dsbot.voice.cloudflare_stt import CloudflareTranscriber
        from dsbot.voice.transcription import read_pcm
        session = self.make_session()
        session.cloud = CloudflareTranscriber('a' * 32, 'fake-key')
        await session.cloud.start()
        from test_transcription import wav_bytes
        session.detect = AsyncMock(side_effect=[[], [VoiceChunk(wav_bytes(), False)]])
        message = SimpleNamespace(guild=SimpleNamespace(id=10), content='!record')
        chat = mock_voice_chat(return_value='answer')
        music = SimpleNamespace(say=AsyncMock())
        interface = VoiceCommandInterface(voice_client(), session, chat, music)
        sink = SimpleNamespace(drain=Mock(side_effect=[(b'\0' * 1920, False), (b'', False)]),
                               set_listening=Mock())
        response = io.BytesIO(b'{"success":true,"result":{"text":"hello"}}')
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                patch('discord.ext.tasks.Loop.start'), patch('urllib.request.urlopen', return_value=response) as http, \
                redirect_stdout(output):
            loop = interface.start_listening(message, sink, 7)
            await loop.coro(message)
            http.assert_not_called()  # Keep collecting until VAD returns a complete phrase.
            await loop.coro(message)
            import base64
            payload = json.loads(http.call_args.args[0].data)
            self.assertTrue(read_pcm(base64.b64decode(payload['audio'])))
            self.assertEqual(list(Path('.').glob('*.wav')), [])
        chat.reserve_voice.assert_called_once()
        self.assertEqual(chat.reserve_voice.call_args.args[:2], (message, 9))
        self.assertEqual(chat.answer_voice.call_args.args[1], 'hello')
        request = music.say.call_args.args[0]
        self.assertEqual(request.content, '!hello')
        self.assertEqual(message.content, '!record')
        music.say.assert_awaited_once_with(request, 'answer', wait=True)
        self.assertEqual(sink.set_listening.call_args_list, [call(False), call(True)])
        lines = [line for line in output.getvalue().splitlines()
                 if not line.startswith(('VAD:', 'Voice INFO:'))]
        self.assertEqual(len(lines), 4)
        self.assertRegex(lines[0], r'^STT: Время преобразования голоса в текст: \d+\.\d{3} с$')
        self.assertEqual(lines[1], 'STT (Cloudflare): hello')
        self.assertRegex(lines[2], r'^LLM: Время ответа: \d+\.\d{3} с$')
        self.assertEqual(lines[3], 'LLM: answer')
        self.assertNotIn('detected words', output.getvalue())

    async def test_empty_stt_stops_before_chat_and_fallback_uses_correct_label(self):
        session = self.make_session()
        session.transcribe = AsyncMock(side_effect=['', 'local words'])
        session.fallback = True
        message = SimpleNamespace(content='!record')
        chat = mock_voice_chat(return_value='local answer')
        music = SimpleNamespace(say=AsyncMock())
        interface = VoiceCommandInterface(voice_client(), session, chat, music)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(output):
            merged = Path(directory) / 'merged.wav'
            merged.touch()
            await interface._process_recording(message, str(merged), chat.reserve_voice())
            chat.answer_voice.assert_not_called()
            music.say.assert_not_called()
            self.assertFalse(merged.exists())
            merged.touch()
            await interface._process_recording(message, str(merged), chat.reserve_voice())
            self.assertFalse(merged.exists())
        self.assertIn('STT (GigaAM): local words', output.getvalue())
        self.assertNotIn('Cloudflare', output.getvalue())
        chat.answer_voice.assert_called_once()
        music.say.assert_awaited_once()

    async def test_tts_uses_stream_source_without_a_shared_audio_file(self):
        guild = object()
        message = SimpleNamespace(guild=guild, author=SimpleNamespace(id=7, voice=object()))
        music = Music(None, None)
        voice = Mock()
        voice.is_playing.return_value = False
        voice.is_paused.return_value = False
        music.guild_voice_client[guild] = voice
        output = io.StringIO()
        with patch('dsbot.music.player.StreamingTTS') as source, redirect_stdout(output):
            await music.say(message, 'spoken answer')
        source.assert_called_once_with('spoken answer', on_error=ANY)
        voice.play.assert_called_once_with(source.return_value, after=ANY, wait_finish=False)
        self.assertEqual(output.getvalue(), '')

    async def test_closed_session_rejects_audio(self):
        session = self.make_session()
        await session.close()
        self.assertEqual(await session.detect(7, b'', 0), [])
        with self.assertRaises(SttError):
            await session.transcribe('no-file-needed')

    async def test_stt_failure_removes_recording_without_reply(self):
        session = self.make_session()
        session.detect = AsyncMock(return_value=[VoiceChunk(b'fake-wav', False)])
        session.transcribe = AsyncMock(side_effect=SttError('Cloudflare HTTP 403'))
        message = SimpleNamespace(guild=SimpleNamespace(id=10), content='!record')
        chat = mock_voice_chat()
        music = SimpleNamespace(say=AsyncMock())
        interface = VoiceCommandInterface(voice_client(), session, chat, music)
        sink = SimpleNamespace(drain=Mock(return_value=(b'', False)))
        with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                patch('discord.ext.tasks.Loop.start'):
            loop = interface.start_listening(message, sink, 7)
            await loop.coro(message)
            self.assertFalse(list(Path('.').glob('*.wav')))
        chat.answer_voice.assert_not_called()
        music.say.assert_not_called()


    async def test_stop_drains_wav_writer_before_cleaning_files(self):
        session = self.make_session()
        session.detect = AsyncMock(return_value=[VoiceChunk(b'fake-wav', False)])
        entered, finish = threading.Event(), threading.Event()
        loop_thread = threading.get_ident()
        writer_threads = []

        def write_wav(filename, data):
            writer_threads.append(threading.get_ident())
            entered.set()
            if not finish.wait(5):
                raise RuntimeError('writer test timed out')
            Path(filename).write_bytes(data)

        message = SimpleNamespace(guild=SimpleNamespace(id=10), content='!record')
        interface = VoiceCommandInterface(voice_client(), session, mock_voice_chat(), None)
        sink = SimpleNamespace(drain=Mock(return_value=(b'\0' * 1920, False)))
        with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                patch('dsbot.voice.core.write_wav', side_effect=write_wav, create=True):
            session.listener = interface.start_listening(message, sink, 7, interval=60)
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                stopping = asyncio.create_task(session.stop())
                await asyncio.sleep(0.02)
                self.assertFalse(stopping.done())
                self.assertNotEqual(writer_threads, [loop_thread])
                finish.set()
                await stopping
            finally:
                finish.set()
                await session.stop()
            self.assertFalse(list(Path('.').glob('*.wav')))

    async def test_stop_running_listener_resets_partial_phrase_but_keeps_models(self):
        session = self.make_session()
        detector = Mock()
        session.detectors[None] = detector
        entered = threading.Event()
        detector.feed.side_effect = lambda *args: (entered.set(), [])[1]
        message = SimpleNamespace(guild=SimpleNamespace(id=10), content='!record')
        interface = VoiceCommandInterface(voice_client(), session, None, None)
        sink = SimpleNamespace(drain=Mock(return_value=(b'pending', False)))
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            session.listener = interface.start_listening(message, sink, 7, interval=60)
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            finally:
                await session.stop()
            self.assertFalse(list(Path('.').glob('*.wav')))
        self.assertEqual(session.detectors, {None: detector})
        self.assertEqual(detector.reset.call_count, 1)
        session.local.close.assert_not_called()



@unittest.skipUnless(AVAILABLE, 'Requires bot runtime dependencies')
class BotVoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app.voice_sessions.clear()

    async def test_music_join_returns_existing_and_moved_client(self):
        guild = object()
        channel = object()
        vc = SimpleNamespace(channel=channel, move_to=AsyncMock())
        message = SimpleNamespace(author=SimpleNamespace(voice=SimpleNamespace(channel=channel)), guild=guild)
        music = Music(SimpleNamespace(voice_clients=[vc]), None)
        with patch('discord.utils.get', return_value=vc):
            self.assertIs(await music.join(message), vc)
            message.author.voice.channel = object()
            self.assertIs(await music.join(message), vc)
        vc.move_to.assert_awaited_once()
        self.assertIs(music.guild_voice_client[guild], vc)

    async def test_music_join_no_author_voice_returns_none(self):
        message = SimpleNamespace(author=SimpleNamespace(voice=None), reply=AsyncMock())
        self.assertIsNone(await Music(SimpleNamespace(), None).join(message))

    async def test_voice_event_ignores_other_users_and_cleans_on_kick(self):
        session = SimpleNamespace(close=AsyncMock())
        app.voice_sessions[10] = session
        with patch.object(app.bot._connection, 'user', SimpleNamespace(id=99)), \
                patch.object(app, 'voice_assistant', True):
            await app.on_voice_state_update(SimpleNamespace(id=1), SimpleNamespace(channel=1), SimpleNamespace(channel=None))
            session.close.assert_not_called()
            await app.on_voice_state_update(SimpleNamespace(id=99, guild=SimpleNamespace(id=10)),
                                            SimpleNamespace(channel=1), SimpleNamespace(channel=None))
        session.close.assert_awaited_once()
        self.assertNotIn(10, app.voice_sessions)

    async def test_repeated_record_does_not_start_second_listener(self):
        vc = SimpleNamespace(is_recording=lambda: True, is_connected=lambda: True)
        session = SimpleNamespace(record_lock=asyncio.Lock(), closed=False)
        message = SimpleNamespace(reply=AsyncMock(), guild=SimpleNamespace(voice_client=vc))
        with patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=vc))), \
                patch.object(app, 'get_voice_session', AsyncMock(return_value=session)):
            await app.start_recording(message)
        message.reply.assert_awaited_once()

    async def test_init_true_does_not_load_models_until_voice_connection(self):
        with patch.object(app, 'Chat'), patch.object(app, 'Music'), patch.object(app, 'RoleManager'), \
                patch('dsbot.voice.stt.SpeechDetector') as model:
            app.init(True)
            self.assertTrue(app.voice_assistant)
            self.assertFalse(app.voice_sessions)
            model.assert_not_called()
            app.init(False)

    async def test_session_is_reused_and_replaced_after_disconnect(self):
        first = SimpleNamespace(start=AsyncMock(), close=AsyncMock())
        second = SimpleNamespace(start=AsyncMock(), close=AsyncMock())
        guild = SimpleNamespace(id=10)
        with patch('dsbot.voice.stt.VoiceSession', side_effect=[first, second]) as factory, \
                patch('dsbot.voice.cloudflare_stt.CloudflareTranscriber'), \
                patch('dsbot.voice.local_stt.LocalTranscriber'), \
                patch.object(app.bot._connection, 'user', SimpleNamespace(id=99)), \
                patch.object(app, 'voice_assistant', True):
            self.assertIs(await app.get_voice_session(guild), first)
            self.assertIs(await app.get_voice_session(guild), first)
            await app.on_voice_state_update(SimpleNamespace(id=99, guild=guild),
                                            SimpleNamespace(channel=1), SimpleNamespace(channel=None))
            self.assertIs(await app.get_voice_session(guild), second)
        self.assertEqual(factory.call_count, 2)
        first.close.assert_awaited_once()

    async def test_end_record_disconnects_and_closes_models(self):
        vc = SimpleNamespace(disconnect=AsyncMock())
        session = SimpleNamespace(closed=False, close=AsyncMock())
        app.voice_sessions[10] = session
        message = SimpleNamespace(guild=SimpleNamespace(id=10, voice_client=vc), reply=AsyncMock())
        await app.stop_recording(message)
        vc.disconnect.assert_awaited_once()
        session.close.assert_awaited_once()
        self.assertTrue(session.closed)
        self.assertNotIn(10, app.voice_sessions)

    async def test_end_record_disconnects_even_without_recording_session(self):
        vc = SimpleNamespace(disconnect=AsyncMock())
        message = SimpleNamespace(guild=SimpleNamespace(id=10, voice_client=vc), reply=AsyncMock())
        await app.stop_recording(message)
        vc.disconnect.assert_awaited_once()

    async def test_end_record_during_load_prevents_late_start(self):
        entered, finish, disconnected = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def load():
            entered.set()
            await finish.wait()

        cloud = SimpleNamespace(start=load, close=AsyncMock())
        local = SimpleNamespace(start=AsyncMock(), close=AsyncMock())
        vc = SimpleNamespace(connected=True, start_recording=Mock())

        async def disconnect():
            vc.connected = False
            disconnected.set()

        vc.disconnect = disconnect
        vc.is_connected = lambda: vc.connected
        message = SimpleNamespace(guild=SimpleNamespace(id=10, voice_client=vc), reply=AsyncMock())
        with patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=vc))), \
                patch('dsbot.voice.cloudflare_stt.CloudflareTranscriber', return_value=cloud), \
                patch('dsbot.voice.local_stt.LocalTranscriber', return_value=local), \
                patch('dsbot.voice.stt.SpeechDetector', return_value=object()):
            starting = asyncio.create_task(app.start_recording(message))
            await asyncio.wait_for(entered.wait(), 2)
            session = app.voice_sessions[10]
            stopping = asyncio.create_task(app.stop_recording(message))
            try:
                await asyncio.wait_for(disconnected.wait(), 2)
                self.assertTrue(session.closed)
                self.assertFalse(vc.connected)
            finally:
                finish.set()
                results = await asyncio.gather(starting, stopping, return_exceptions=True)
            self.assertTrue(all(result is None for result in results))
        vc.start_recording.assert_not_called()
        self.assertEqual(session.detectors, {})
        self.assertNotIn(10, app.voice_sessions)
        local.close.assert_awaited()

    async def test_disconnect_failure_still_closes_models_without_success_reply(self):
        vc = SimpleNamespace(disconnect=AsyncMock(side_effect=RuntimeError('disconnect failed')))
        session = SimpleNamespace(closed=False, close=AsyncMock())
        app.voice_sessions[10] = session
        message = SimpleNamespace(guild=SimpleNamespace(id=10, voice_client=vc), reply=AsyncMock())
        with self.assertRaises(RuntimeError):
            await app.stop_recording(message)
        session.close.assert_awaited_once()
        message.reply.assert_not_called()

    async def test_disconnect_does_not_close_other_guild_session(self):
        first = SimpleNamespace(close=AsyncMock())
        second = SimpleNamespace(close=AsyncMock())
        app.voice_sessions.update({10: first, 20: second})
        with patch.object(app.bot._connection, 'user', SimpleNamespace(id=99)), \
                patch.object(app, 'voice_assistant', True):
            await app.on_voice_state_update(SimpleNamespace(id=99, guild=SimpleNamespace(id=10)),
                                            SimpleNamespace(channel=1), SimpleNamespace(channel=None))
        first.close.assert_awaited_once()
        second.close.assert_not_called()
        self.assertIs(app.voice_sessions[20], second)


if __name__ == '__main__':
    unittest.main()
