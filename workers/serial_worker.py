import time
from typing import Optional, Tuple, Set

from PyQt6.QtCore import QObject, pyqtSignal

from models.data_models import ImuSample


class SerialImuWorker(QObject):
    """
    Worker de leitura serial de IMUs.
    Protocolo esperado por linha:  id,roll,pitch
    Ex: "1,12.3,-4.8"
    """

    sample_ready = pyqtSignal(int, object)   # imu_id, ImuSample
    status_changed = pyqtSignal(bool)        # serial conectado?

    def __init__(self, baud: int = 115200):
        super().__init__()
        self._stop = False

        self._port: str = ""
        self._baud: int = int(baud)

        self._serial = None
        self._connected = False
        self._want_connect = False

        self._enabled_ids: Set[int] = {1, 2, 3, 4}

        # ✅ usado para sincronizar com camera (frame_idx vindo do main)
        self._latest_frame_idx: int = 0

    # -----------------------------
    # Public API usada pelo main
    # -----------------------------
    def set_enabled_ids(self, enabled_ids: Set[int]):
        self._enabled_ids = set(enabled_ids)

    def set_latest_frame_idx(self, frame_idx: int):
        # ✅ método que seu main.py está chamando
        try:
            self._latest_frame_idx = int(frame_idx)
        except Exception:
            self._latest_frame_idx = 0

    def connect_serial(self, port: str, baud: Optional[int] = None):
        self._port = (port or "").strip()
        if baud is not None:
            self._baud = int(baud)
        self._want_connect = True

    def disconnect_serial(self):
        self._want_connect = False
        self._close()

    def stop(self):
        self._stop = True
        self._close()

    # -----------------------------
    # Internals
    # -----------------------------
    def _close(self):
        try:
            if self._serial is not None:
                self._serial.close()
        except Exception:
            pass
        self._serial = None

        if self._connected:
            self._connected = False
            self.status_changed.emit(False)

    def _try_open(self) -> bool:
        try:
            import serial
        except Exception:
            return False

        if not self._port:
            return False

        try:
            self._serial = serial.Serial(self._port, self._baud, timeout=0.1)
            return True
        except Exception:
            self._serial = None
            return False

    @staticmethod
    def _parse_line(line: str) -> Optional[Tuple[int, float, float]]:
        """
        Retorna (imu_id, roll, pitch) ou None se inválido.
        """
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            return None
        try:
            imu_id = int(parts[0])
            roll = float(parts[1])
            pitch = float(parts[2])
            if imu_id not in (1, 2, 3, 4):
                return None
            return imu_id, roll, pitch
        except Exception:
            return None

    def run(self):
        self._stop = False
        self.status_changed.emit(False)

        while not self._stop:
            if not self._want_connect:
                time.sleep(0.05)
                continue

            # tenta abrir se necessário
            if self._serial is None:
                ok = self._try_open()
                self._connected = bool(ok)
                self.status_changed.emit(self._connected)
                if not ok:
                    time.sleep(0.5)
                    continue

            # lê linha
            try:
                raw = self._serial.readline()
                if not raw:
                    continue

                line = raw.decode(errors="ignore").strip()
                if not line:
                    continue

                parsed = self._parse_line(line)
                if parsed is None:
                    continue

                imu_id, roll, pitch = parsed

                if imu_id not in self._enabled_ids:
                    continue

                # ✅ frame_idx sincronizado com camera (se disponível)
                fi = int(self._latest_frame_idx)

                self.sample_ready.emit(
                    imu_id,
                    ImuSample(
                        roll=roll,
                        pitch=pitch,
                        ts=time.time(),
                        frame_idx=fi
                    )
                )

            except Exception:
                # caiu a serial: fecha e tenta reconectar
                self._close()
                time.sleep(0.2)

        self._close()
