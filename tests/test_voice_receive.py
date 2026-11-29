"""Pinned Pycord receive API tests, without Discord sockets or model loading."""
import asyncio
from contextlib import redirect_stdout
import importlib.util
import inspect
import io
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

AVAILABLE = importlib.util.find_spec('discord') is not None
if AVAILABLE:
    from dsbot import bot as app
    from discord import Object, opus
    from discord.utils import MISSING
    from discord.voice import VoiceData
    from discord.voice.receive.reader import AudioReader
    from discord.voice.receive.router import PacketRouter
    from dsbot.voice.sinks import StreamSink
    from dsbot.music.player import RecordingVoiceClient


def voice_client():
    """Real SDK object; only its Discord connection and network workers are fake."""
    client = RecordingVoiceClient.__new__(RecordingVoiceClient)
    sender = Object(id=42)
    guild = SimpleNamespace(get_member=Mock(return_value=sender))
    client.channel = SimpleNamespace(id=9, guild=guild)
    client.client = SimpleNamespace(get_user=Mock(return_value=sender))
    client._connection = SimpleNamespace(mode='xsalsa20_poly1305', secret_key=bytes(32),
        dave_session=None, add_socket_listener=Mock(), remove_socket_listener=Mock())
    client._reader = MISSING
    client._reader_stop = threading.Lock()
    client._recording_sink = None
    client._player = client._player_future = None
    client._ssrc_to_id = {101: 42}
    client.is_connected = lambda: True
    return client


@unittest.skipUnless(AVAILABLE, 'Requires bot runtime dependencies')
class VoiceReceiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_is_recording_reads_reader_once_during_detachment(self):
        client = voice_client()
        with patch('threading.Thread.start'):
            client.start_recording(StreamSink())
        reader = client._reader
        try:
            with patch.object(RecordingVoiceClient, '_reader', new_callable=PropertyMock,
                              create=True, side_effect=[reader, MISSING, MISSING]):
                self.assertTrue(client.is_recording())
                self.assertFalse(client.is_recording())
        finally:
            client.stop_recording()

    async def test_real_client_first_record_repeated_record_and_restart(self):
        client = voice_client()
        session = SimpleNamespace(record_lock=asyncio.Lock(), closed=False,
                                  stop=AsyncMock(), reset_detector=AsyncMock(), listener=None)
        listener = object()
        message = SimpleNamespace(guild=SimpleNamespace(id=10, voice_client=client),
                                  author=SimpleNamespace(id=42), channel=object(), reply=AsyncMock())
        # Execute real VoiceClient/AudioReader startup. Prevent network worker threads only.
        with patch('threading.Thread.start'), \
                patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))), \
                patch.object(app, 'get_voice_session', AsyncMock(return_value=session)), \
                patch.object(app, 'recording_finished', Mock(wraps=app.recording_finished)) as finished, \
                patch('dsbot.voice.core.VoiceCommandInterface.start_listening',
                      Mock(return_value=listener)) as listen:
            try:
                self.assertFalse(hasattr(client, 'recording'))
                self.assertFalse(client.is_recording())
                await app.start_recording(message)
                self.assertTrue(client.is_recording())
                first_sink = client._reader.sink
                self.assertIs(first_sink.client, client)
                self.assertEqual(first_sink.channel_id, client.channel.id)
                first_sink.write(VoiceData(None, Object(id=77), pcm=b'other'), Object(id=77))
                self.assertEqual(first_sink.audio_data, {})
                first_sink.write(VoiceData(None, message.author, pcm=b'author'), message.author)
                self.assertEqual(first_sink.read(42), b'author')
                self.assertFalse(inspect.iscoroutinefunction(client._reader.after))
                self.assertIs(session.listener, listener)
                await app.start_recording(message)
                listen.assert_called_once()
                message.reply.assert_awaited_once_with('Запись уже идёт!')
                client.stop()
                self.assertTrue(first_sink.finished)
                self.assertEqual(first_sink.audio_data, {})
                finished.assert_called_once_with(first_sink, 42)
                self.assertFalse(client.is_recording())
                await app.start_recording(message)
                self.assertTrue(client.is_recording())
                self.assertIsNot(client._reader.sink, first_sink)
                second_sink = client._reader.sink
                self.assertEqual(listen.call_count, 2)
            finally:
                client.stop()
        self.assertFalse(client.is_recording())
        self.assertEqual(finished.call_count, 2)
        finished.assert_called_with(second_sink, 42)
        self.assertEqual(client._connection.add_socket_listener.call_count, 2)
        self.assertEqual(client._connection.remove_socket_listener.call_count, 2)

    async def test_record_waits_for_detachment_and_ignores_stale_worker_stop(self):
        client = voice_client()
        session = SimpleNamespace(record_lock=asyncio.Lock(), closed=False,
                                  stop=AsyncMock(), reset_detector=AsyncMock(), listener=None)
        message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=42),
                                  reply=AsyncMock())
        entered, release = threading.Event(), threading.Event()
        output = io.StringIO()
        with (
            patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))),
            patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
            patch('dsbot.voice.core.VoiceCommandInterface.start_listening') as listen,
            redirect_stdout(output),
        ):
            with patch('threading.Thread.start'):
                await app.start_recording(message)
            old_reader = client._reader
            old_reader.error = RuntimeError('details')
            cleanup = old_reader.sink.cleanup

            def delayed_cleanup():
                entered.set()
                try:
                    if not release.wait(3):
                        raise RuntimeError('test timeout')
                finally:
                    cleanup()

            with patch.object(old_reader.sink, 'cleanup', side_effect=delayed_cleanup):
                stopping = asyncio.create_task(asyncio.to_thread(client.stop_recording))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                    self.assertFalse(client.is_recording())
                    # A second stop must return without clearing the reference or waiting for cleanup.
                    await asyncio.wait_for(asyncio.to_thread(client.stop), 2)
                    await app.start_recording(message)
                    self.assertIs(client._reader, old_reader)
                    message.reply.assert_awaited_once_with(
                        'Предыдущая запись ещё останавливается. Попробуйте ещё раз.')
                    listen.assert_called_once()
                finally:
                    release.set()
                    await stopping

            self.assertIs(client._reader, MISSING)
            with patch('threading.Thread.start'):
                await app.start_recording(message)
            try:
                self.assertTrue(client.is_recording())
                self.assertIsNot(client._reader, old_reader)
                new_reader = client._reader
                # A late router from the old recording must not stop the replacement.
                router = old_reader.packet_router
                with patch.object(router, '_do_run'):
                    router.start()
                    await asyncio.to_thread(router.join, 2)
                self.assertFalse(router.is_alive())
                self.assertIs(client._reader, new_reader)
                self.assertTrue(client.is_recording())
                self.assertEqual(listen.call_count, 2)
            finally:
                client.stop_recording()
        self.assertIn('Voice ERROR: receive channel=9 user=42 error=RuntimeError', output.getvalue())

    async def test_disconnect_completes_if_worker_detaches_reader_first(self):
        client = voice_client()
        sink = StreamSink()
        with patch('threading.Thread.start'):
            client.start_recording(sink)
        client._connection.disconnect = AsyncMock()
        stop_recording = client.stop_recording

        def finish_other_stop_first():
            worker = threading.Thread(target=stop_recording)
            worker.start()
            worker.join(2)
            self.assertFalse(worker.is_alive())
            self.assertIs(client._reader, MISSING)
            stop_recording()

        with patch.object(client, 'stop_recording', side_effect=finish_other_stop_first), \
                patch.object(client, 'cleanup'):
            await client.disconnect()

        client._connection.disconnect.assert_awaited_once_with(force=False, wait=True)
        self.assertTrue(sink.finished)
        self.assertIs(client._reader, MISSING)

    async def test_direct_reader_stop_and_client_stop_clean_up_only_once(self):
        client = voice_client()
        sink = StreamSink()
        finished = Mock()
        with patch('threading.Thread.start'):
            client.start_recording(sink, finished, 42)
        reader = sink.reader
        entered, release = threading.Event(), threading.Event()
        direct_stop = threading.Thread(target=reader.stop)
        active = reader.active

        def read_or_set_active(*value):
            nonlocal active
            if value:
                active, = value
                return
            was_active = active
            if threading.current_thread() is direct_stop and not entered.is_set():
                entered.set()
                release.wait(3)
            return was_active

        with patch.object(AudioReader, 'active', new_callable=PropertyMock,
                          create=True, side_effect=read_or_set_active):
            direct_stop.start()
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                client.stop_recording()
            finally:
                release.set()
                await asyncio.to_thread(direct_stop.join, 2)

        self.assertFalse(direct_stop.is_alive())
        self.assertIs(client._reader, MISSING)
        self.assertTrue(sink.finished)
        client._connection.remove_socket_listener.assert_called_once_with(reader.callback)
        finished.assert_called_once_with(sink, 42)

    async def test_router_failure_before_activation_cleans_up_and_allows_retry(self):
        client = voice_client()
        session = SimpleNamespace(record_lock=asyncio.Lock(), closed=False,
                                  stop=AsyncMock(), reset_detector=AsyncMock(), listener=None)
        message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=42),
                                  reply=AsyncMock())
        original_start = threading.Thread.start
        failed = []

        def fail_router_during_start(worker):
            if isinstance(worker, PacketRouter):
                failed.append(worker.reader)
                original_start(worker)
                worker.join(2)
                self.assertFalse(worker.is_alive())
                self.assertFalse(worker.reader.active)

        with (
            patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))),
            patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
            patch('dsbot.voice.core.VoiceCommandInterface.start_listening') as listen,
        ):
            with (
                patch('threading.Thread.start', autospec=True, side_effect=fail_router_during_start),
                patch.object(PacketRouter, '_do_run', side_effect=RuntimeError('router details')),
                self.assertLogs('discord.voice.receive.router'),
                redirect_stdout(io.StringIO()) as output,
            ):
                await app.start_recording(message)
            reader, = failed
            self.assertFalse(reader.active)
            self.assertTrue(reader.sink.finished)
            self.assertIs(client._reader, MISSING)
            client._connection.remove_socket_listener.assert_called_once_with(reader.callback)
            self.assertIn('Voice ERROR: receive channel=9 user=42 error=RuntimeError', output.getvalue())
            message.reply.assert_awaited_once()
            listen.assert_not_called()
            with patch('threading.Thread.start'):
                await app.start_recording(message)
            try:
                self.assertTrue(client.is_recording())
                listen.assert_called_once()
            finally:
                client.stop_recording()

    async def test_router_owns_stop_lock_before_record_checks_startup(self):
        client = voice_client()
        session = SimpleNamespace(record_lock=asyncio.Lock(), closed=False,
                                  stop=AsyncMock(), reset_detector=AsyncMock(), listener=None)
        message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=42),
                                  reply=AsyncMock())
        lock = client._reader_stop
        router_requested_stop = threading.Event()
        reader_started = threading.Event()
        router_entered_stop = threading.Event()
        release_stop = threading.Event()
        original_start = threading.Thread.start
        original_stop = AudioReader.stop
        self_test = self
        routers = []

        class OrderedStopLock:
            def locked(self):
                return lock.locked()

            def __enter__(self):
                lock.acquire()

            def __exit__(self, *exc):
                lock.release()
                reader_started.set()
                self_test.assertTrue(router_entered_stop.wait(2))

            def acquire(self, *, blocking):
                if isinstance(threading.current_thread(), PacketRouter):
                    router_requested_stop.set()
                    self_test.assertTrue(reader_started.wait(2))
                return lock.acquire(blocking=blocking)

            def release(self):
                lock.release()

        def start_router(worker):
            if isinstance(worker, PacketRouter):
                routers.append(worker)
                original_start(worker)
                self.assertTrue(router_requested_stop.wait(2))
                self.assertFalse(worker.reader.active)

        def delay_reader_stop(reader):
            router_entered_stop.set()
            self.assertTrue(release_stop.wait(2))
            original_stop(reader)

        with (
            patch.object(client, '_reader_stop', OrderedStopLock()),
            patch.object(threading.Thread, 'start', start_router),
            patch.object(PacketRouter, '_do_run', side_effect=RuntimeError('router failure')),
            patch.object(AudioReader, 'stop', delay_reader_stop),
            patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))),
            patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
            patch('dsbot.voice.core.VoiceCommandInterface.start_listening') as listen,
            self.assertLogs('discord.voice.receive.router'),
        ):
            try:
                await app.start_recording(message)
                self.assertTrue(client.is_recording())
                self.assertTrue(routers[0].reader.stop_requested)
                listen.assert_not_called()
                message.reply.assert_awaited_once_with(
                    'Приём аудио завершился при запуске. Попробуйте ещё раз.')
            finally:
                release_stop.set()
                for router in routers:
                    router.join(2)
                    self.assertFalse(router.is_alive())

        (router,) = routers
        self.assertTrue(router.reader.sink.finished)
        self.assertIs(client._reader, MISSING)
        client._connection.remove_socket_listener.assert_called_once_with(router.reader.callback)

    async def test_partial_reader_start_cleans_up_and_allows_record_retry(self):
        client = voice_client()
        session = SimpleNamespace(record_lock=asyncio.Lock(), closed=False,
                                  stop=AsyncMock(), reset_detector=AsyncMock(), listener=None)
        message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=42),
                                  reply=AsyncMock())
        with (
            patch('threading.Thread.start'),
            patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))),
            patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
            patch('dsbot.voice.core.VoiceCommandInterface.start_listening') as listen,
            redirect_stdout(io.StringIO()) as output,
        ):
            with patch('discord.voice.receive.reader.UDPKeepAlive.start',
                       side_effect=RuntimeError('startup details')):
                await app.start_recording(message)

            sink = client._recording_sink
            self.assertTrue(sink.finished)
            self.assertIs(client._reader, MISSING)
            client._connection.remove_socket_listener.assert_called_once_with(sink.reader.callback)
            message.reply.assert_awaited_once_with(
                'Приём аудио завершился при запуске. Попробуйте ещё раз.')
            listen.assert_not_called()
            self.assertIn('Voice ERROR: receive channel=9 user=42 error=RuntimeError', output.getvalue())
            self.assertNotIn('startup details', output.getvalue())

            try:
                await app.start_recording(message)
                self.assertTrue(client.is_recording())
                listen.assert_called_once()
            finally:
                client.stop_recording()

    async def test_reader_construction_failure_cleans_sink_and_allows_record_retry(self):
        client = voice_client()
        session = SimpleNamespace(record_lock=asyncio.Lock(), closed=False,
                                  stop=AsyncMock(), reset_detector=AsyncMock(), listener=None)
        message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=42),
                                  reply=AsyncMock())
        failed_sink = StreamSink(channel_id=9)
        with (
            patch('threading.Thread.start'),
            patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))),
            patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
            patch('dsbot.voice.core.VoiceCommandInterface.start_listening') as listen,
            redirect_stdout(io.StringIO()) as output,
        ):
            with (
                patch('dsbot.voice.sinks.StreamSink', return_value=failed_sink),
                patch('discord.voice.receive.reader.PacketDecryptor',
                      side_effect=RuntimeError('constructor details')),
            ):
                await app.start_recording(message)

            self.assertTrue(failed_sink.finished)
            self.assertIs(client._reader, MISSING)
            client._connection.add_socket_listener.assert_not_called()
            client._connection.remove_socket_listener.assert_not_called()
            message.reply.assert_awaited_once_with(
                'Приём аудио завершился при запуске. Попробуйте ещё раз.')
            listen.assert_not_called()
            self.assertIn('Voice ERROR: receive channel=9 user=42 error=RuntimeError', output.getvalue())
            self.assertNotIn('constructor details', output.getvalue())

            try:
                await app.start_recording(message)
                self.assertTrue(client.is_recording())
                listen.assert_called_once()
            finally:
                client.stop_recording()

    async def test_real_opus_decoder_and_router_feed_incremental_pcm(self):
        client = voice_client()
        sink = StreamSink()
        sink.init(client)
        reader = AudioReader(sink, client)
        decoder = reader.packet_router.get_decoder(101)
        pcm = b'\0' * opus.Encoder.FRAME_SIZE
        encoded = opus.Encoder().encode(pcm, opus.Encoder.SAMPLES_PER_FRAME)
        packet = SimpleNamespace(sequence=1, timestamp=960, decrypted_data=encoded)
        data = decoder._process_packet(packet)
        self.assertIsInstance(data, VoiceData)
        self.assertEqual(len(data.pcm), len(pcm))
        self.assertEqual(data.source.id, 42)
        router = reader.packet_router
        decoder.pop_data = Mock(return_value=data)
        router.waiter.register(decoder)
        original_write = sink.write

        def write_once(received, sender):
            original_write(received, sender)
            router._end_thread.set()

        with patch.object(sink, 'write', side_effect=write_once):
            router._do_run()
        self.assertEqual(sink.read(42), data.pcm)
        self.assertEqual(sink.read(42), b'')
        sink.write(data, data.source)
        self.assertEqual(sink.read(42), data.pcm)
        self.assertEqual(sink.read(42), b'')

    async def test_filter_uses_numeric_user_id_and_unknown_sender_is_ignored(self):
        sink = StreamSink(filters={'users': [42]})
        sender = Object(id=42)
        other = Object(id=77)
        sink.write(VoiceData(None, sender, pcm=b'allowed'), sender)
        sink.write(VoiceData(None, other, pcm=b'filtered'), other)
        sink.write(VoiceData(None, None, pcm=b'unknown'), None)
        self.assertEqual(sink.read(42), b'allowed')
        with self.assertRaises(KeyError):
            sink.read(77)
        with self.assertRaises(KeyError):
            sink.read(None)

    async def test_repeated_reads_release_history_and_keep_participants_separate(self):
        sink = StreamSink(filters={'users': [42, 77]})
        for index in range(100):
            for user_id in (42, 77):
                sender = Object(id=user_id)
                payload = bytes([index, user_id]) * 1024
                sink.write(VoiceData(None, sender, pcm=payload), sender)
            self.assertEqual(sink.read(42), bytes([index, 42]) * 1024)
            self.assertEqual(sink.audio_data[42].file.getbuffer().nbytes, 0)
            self.assertEqual(sink.read(77), bytes([index, 77]) * 1024)
            self.assertEqual(sink.audio_data[77].file.getbuffer().nbytes, 0)
            self.assertEqual(sink.read(42), b'')
        sink.cleanup()

    async def test_overflow_discards_old_pcm_and_reports_gap_once(self):
        sink = StreamSink(channel_id=9)
        sender = Object(id=42)
        payload = bytes(sink.MAX_PCM_BYTES)
        output = io.StringIO()
        with redirect_stdout(output):
            sink.write(VoiceData(None, sender, pcm=payload), sender)
            self.assertEqual(sink.audio_data[42].file.getbuffer().nbytes, len(payload))
            for _ in range(2):
                sink.write(VoiceData(None, sender, pcm=payload + b'over'), sender)
            sink.write(VoiceData(None, sender, pcm=b'next'), sender)
        self.assertEqual(sink.drain(42), (b'next', True))
        self.assertEqual(sink.drain(42), (b'', False))
        self.assertEqual(output.getvalue().count('pcm_overflow'), 1)
        self.assertIn('pcm_overflow channel=9 user=42', output.getvalue())
        self.assertEqual(sink.audio_data[42].file.getbuffer().nbytes, 0)
        sink.cleanup()

    async def test_participant_limit_applies_even_after_draining_existing_users(self):
        sink = StreamSink(channel_id=9)
        output = io.StringIO()
        with redirect_stdout(output):
            for user_id in range(1, 35):
                sender = Object(id=user_id)
                sink.write(VoiceData(None, sender, pcm=b'data'), sender)
            for user_id in range(1, 33):
                self.assertEqual(sink.drain(user_id), (b'data', False))
            sender = Object(id=33)
            sink.write(VoiceData(None, sender, pcm=b'late'), sender)
        self.assertEqual(len(sink.audio_data), 32)
        self.assertNotIn(33, sink.audio_data)
        self.assertEqual(output.getvalue().count('participant_limit'), 1)
        self.assertIn('participant_limit channel=9 user=33', output.getvalue())
        sink.cleanup()

    async def test_concurrent_write_and_read_preserve_all_pcm_in_order(self):
        sink = StreamSink()
        sender = Object(id=42)
        sink.write(VoiceData(None, sender, pcm=b''), sender)
        rendezvous = threading.Barrier(2, timeout=5)
        failures = []

        def produce():
            try:
                for batch in range(50):
                    rendezvous.wait()
                    for index in range(100):
                        payload = (batch * 100 + index).to_bytes(4, 'little')
                        sink.write(VoiceData(None, sender, pcm=payload), sender)
                    rendezvous.wait()
            except BaseException as error:
                failures.append(error)
                rendezvous.abort()

        writer = threading.Thread(target=produce)
        received = bytearray()
        writer.start()
        try:
            for _ in range(50):
                rendezvous.wait()
                received.extend(sink.read(42))
                rendezvous.wait()
                received.extend(sink.read(42))
        except BaseException:
            rendezvous.abort()
            raise
        finally:
            writer.join(timeout=5)
        self.assertFalse(writer.is_alive())
        self.assertEqual(failures, [])
        expected = b''.join(index.to_bytes(4, 'little') for index in range(5000))
        self.assertEqual(received, expected)
        self.assertEqual(sink.read(42), b'')
        sink.cleanup()

    async def test_cleanup_releases_unread_audio_and_rejects_late_writes(self):
        sink = StreamSink()
        sender = Object(id=42)
        sink.write(VoiceData(None, sender, pcm=b'pending'), sender)
        audio_file = sink.audio_data[42].file
        sink.cleanup()
        self.assertTrue(audio_file.closed)
        self.assertEqual(sink.audio_data, {})
        sink.write(VoiceData(None, sender, pcm=b'late'), sender)
        self.assertEqual(sink.audio_data, {})
        with self.assertRaises(KeyError):
            sink.read(42)
        sink.cleanup()

    async def test_reader_callback_is_sync_and_reports_recording_context(self):
        output = io.StringIO()
        self.assertFalse(inspect.iscoroutinefunction(app.recording_finished))
        with redirect_stdout(output):
            sink = SimpleNamespace(channel_id=9, reader=SimpleNamespace(error=None))
            app.recording_finished(sink, 42)
            self.assertEqual(output.getvalue(), '')
            sink.reader.error = RuntimeError('fake-secret')
            app.recording_finished(sink, 42)
        self.assertIn('Voice ERROR: receive channel=9 user=42 error=RuntimeError', output.getvalue())
        self.assertNotIn('fake-secret', output.getvalue())

    async def test_real_router_diagnostics_hide_exception_text_before_callback(self):
        client = voice_client()
        session = SimpleNamespace(record_lock=asyncio.Lock(), closed=False,
                                  stop=AsyncMock(), reset_detector=AsyncMock(), listener=None)
        message = SimpleNamespace(guild=SimpleNamespace(id=10), author=SimpleNamespace(id=42))
        output = io.StringIO()
        with (
            patch('threading.Thread.start'),
            patch.object(app, 'music', SimpleNamespace(join=AsyncMock(return_value=client))),
            patch.object(app, 'get_voice_session', AsyncMock(return_value=session)),
            patch('dsbot.voice.core.VoiceCommandInterface.start_listening'),
            redirect_stdout(output),
        ):
            await app.start_recording(message)
            router = client._reader.packet_router
            with self.assertLogs('discord.voice.receive.router') as log, \
                    patch.object(router, '_do_run', side_effect=RuntimeError('fake-secret')):
                router.run()
        self.assertFalse(client.is_recording())
        self.assertIn('error=RuntimeError', '\n'.join(log.output))
        self.assertIn('Voice ERROR: receive channel=9 user=42 error=RuntimeError', output.getvalue())
        self.assertNotIn('fake-secret', output.getvalue() + '\n'.join(log.output))

    async def test_receive_logs_only_first_packet_without_pcm_content(self):
        sink = StreamSink(channel_id=9)
        sender = Object(id=42)
        payload = b'fake-secret'
        output = io.StringIO()
        with redirect_stdout(output):
            sink.write(VoiceData(None, None, pcm=payload), None)
            for _ in range(249):
                sink.write(VoiceData(None, sender, pcm=payload), sender)
        self.assertEqual(sink.read(42), payload * 249)
        self.assertEqual(output.getvalue(), 'Voice INFO: first_pcm channel=9 user=42\n')
