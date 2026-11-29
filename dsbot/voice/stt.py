from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
import io
import asyncio
from struct import error as StructError, unpack
import wave
from .vad import SpeechDetector
from .transcription import QuotaExceeded, SttError, Transcriber, run_blocking


class VadStartupError(SttError):
    """Initial VAD construction failed during voice session startup."""

    def __init__(self, error):
        self.error_type = type(error).__name__
        super().__init__(f'vad_start error={self.error_type}')


class FatalVoiceError(RuntimeError):
    def __init__(self, stage, error):
        super().__init__(f'{stage} error={type(error).__name__}')


def _validate_wav(stream):
    with wave.open(stream, 'rb') as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                wav.getcomptype()) != (1, 2, 16000, 'NONE'):
            raise wave.Error('Expected mono PCM16/16000Hz WAV')
        # wave.getnframes() rounds the declared data size down to whole frames.
        if wav._data_chunk.chunksize % wav.getsampwidth():
            raise wave.Error('Partial PCM frame')
        frames = wav.getnframes()
        if not frames:
            raise wave.Error('Empty PCM')
        wav.setpos(frames - 1)
        if len(wav.readframes(1)) != wav.getsampwidth() * wav.getnchannels():
            raise wave.Error('Truncated PCM')
    _validate_riff_chunks(stream)


def _validate_riff_chunks(stream):
    stream.seek(12)
    fmt_seen = False
    while header := stream.read(8):
        name, size = unpack('<4sI', header)
        if name == b'fmt ':
            if fmt_seen or size < 16:
                raise wave.Error('Invalid or repeated fmt chunk')
            pcm_format, _, _, byte_rate, block_align, bits = unpack('<HHIIHH', stream.read(16))
            if (pcm_format, byte_rate, block_align, bits) != (1, 32000, 2, 16):
                raise wave.Error('Expected a mono PCM16/16000Hz WAV header')
            fmt_seen = True
            size -= 16
        elif name == b'data' and fmt_seen:
            stream.seek(0)
            return
        stream.seek(size + size % 2, io.SEEK_CUR)
    raise wave.Error('Missing fmt or data chunk')


def _prepare_wav(filename):
    with open(filename, 'rb') as stream:
        _validate_wav(stream)
        return (AudioSegment.from_wav(stream).set_frame_rate(16000)
                .export(io.BytesIO(), format='wav').getvalue())


class VoiceSession:
    """Models and quota state live only for one guild voice connection."""

    def __init__(self, cloud: Transcriber, local: Transcriber):
        self.cloud, self.local = cloud, local
        self.detectors = {}
        self.listener = None
        self.closed = self.fallback = False
        self.started = False
        self.lock, self.vad_lock, self.record_lock = asyncio.Lock(), asyncio.Lock(), asyncio.Lock()

    async def start(self):
        async with self.lock:
            if self.closed:
                raise SttError('Voice session is closed')
            if not self.started:
                try:
                    await self.cloud.start()
                    await self.local.start()
                    try:
                        self.detectors[None] = await run_blocking(SpeechDetector)
                    except Exception as error:
                        raise VadStartupError(error) from None
                    self.started = True
                    print('STT: Модели распознавания речи загружены, бот готов слушать')
                except BaseException:
                    await self.local.close()
                    await self.cloud.close()
                    raise

    async def detect(self, user_id, pcm, now, *, channel_id=None, gap=False):
        async with self.vad_lock:
            if self.closed:
                return []
            detector = self.detectors.get(user_id)
            if detector is None:
                if not pcm:
                    return []
                detector = self.detectors.pop(None, None)
                if detector is None:
                    detector = await run_blocking(SpeechDetector)
                self.detectors[user_id] = detector
            if gap:
                await run_blocking(detector.reset)
            return await run_blocking(detector.feed, pcm, now, user_id, channel_id)

    async def reset_detector(self, *, release_users=False, prepare_recording=False):
        """Preparing a recording also releases old user state and ensures a warm detector."""
        async with self.vad_lock:
            if release_users or prepare_recording:
                warm = next(iter(self.detectors.values()), None)
                self.detectors.clear()
                if warm is not None:
                    await run_blocking(warm.reset)
                    self.detectors[None] = warm
                elif prepare_recording:
                    self.detectors[None] = await run_blocking(SpeechDetector)
                return
            for user_id, detector in tuple(self.detectors.items()):
                try:
                    await run_blocking(detector.reset)
                except Exception:
                    del self.detectors[user_id]
                    raise

    async def transcribe(self, filename: str, *, is_active=None) -> str:
        async with self.lock:
            if self.closed:
                raise SttError('Voice session is closed')
            try:
                wav = await run_blocking(_prepare_wav, filename)
            except (OSError, CouldntDecodeError, wave.Error, EOFError, StructError, RuntimeError) as error:
                raise FatalVoiceError('wav_read', error) from None
            if is_active is not None and not is_active():
                return ''
            if not self.fallback:
                try:
                    return await self.cloud.transcribe(wav, is_active=is_active)
                except QuotaExceeded:
                    self.fallback = True
                    print('STT backend=local reason=quota')
                    if is_active is not None and not is_active():
                        return ''
            return await self.local.transcribe(wav, is_active=is_active)

    async def stop(self):
        if self.listener:
            listener, self.listener = self.listener, None
            listener.cancel()
            if listener.get_task():
                await asyncio.gather(listener.get_task(), return_exceptions=True)

    async def close(self):
        self.closed = True
        async with self.record_lock:
            await self.stop()
            async with self.lock:
                async with self.vad_lock:
                    self.detectors.clear()
                await self.local.close()
                await self.cloud.close()
