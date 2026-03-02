# workers/serial_worker.py
import time
import re
from typing import Optional, Set, Tuple

from PyQt6.QtCore import QObject, pyqtSignal

try:
    import serial  # pyserial

except Exception:
    serial = None

from models.data_models import ImuSample


class SerialImuWorker(QObject):
    """
    Espera 14 dados por linha:
      ts_ms, seq, r1,p1,y1, r2,p2,y2, r3,p3,y3, r4,p4,y4

    Separadores aceitos: tab, espaço, vírgula (ou mistura).

    Emite:
      sample_ready(imu_id:int, sample:ImuSample)
      status_changed(connected:bool)
    """
    sample_ready = pyqtSignal(int, object)   # imu_id, ImuSample
    status_changed = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self._stop = False

        self._ser: Optional["serial.Serial"] = None
        self._port: Optional[str] = None
        self._baud: int = 230400
        self._connected = False

        self._enabled_ids: Set[int] = {1, 2, 3, 4}
        self._latest_frame_idx = 0

        # seq monitoring
        self._last_seq: Optional[int] = None

    # ========= control API =========
    def set_enabled_ids(self, ids: Set[int]):
        self._enabled_ids = set(ids or [])

    def set_latest_frame_idx(self, frame_idx: int):
        try:
            self._latest_frame_idx = int(frame_idx)
        except Exception:
            self._latest_frame_idx = 0

    def connect_serial(self, port: str, baud: int = 115200):
        self._port = (port or "").strip()
        self._baud = int(baud)
        # conexão real acontece dentro de run()

    def disconnect_serial(self):
        self._safe_close()

    def stop(self):
        self._stop = True
        self._safe_close()

    # ========= internals =========
    def _safe_close(self):
        try:
            if self._ser is not None:
                self._ser.close()
        except Exception:
            pass
        self._ser = None
        if self._connected:
            self._connected = False
            self.status_changed.emit(False)

    def _ensure_connected(self):
        if not self._port:
            return

        if self._ser is not None and getattr(self._ser, "is_open", False):
            return

        if serial is None:
            print("[SerialImuWorker] pyserial não instalado.")
            self._safe_close()
            return

        try:
            self._ser = serial.Serial(self._port, self._baud, timeout=0.2)
            self._connected = True
            self.status_changed.emit(True)
            print(f"[SerialImuWorker] Conectado em {self._port} @ {self._baud}")
        except Exception as e:
            print("[SerialImuWorker] Falha ao conectar:", e)
            self._safe_close()

    @staticmethod
    def _split_tokens(line: str):
        """
        Divide por vírgula OU espaços OU tabs (um ou mais).
        """
        return [t for t in re.split(r"[,\t ]+", line.strip()) if t]

    def _parse_line_14(self, line: str) -> Optional[Tuple[int, int, list]]:
        """
        Retorna (ts_ms:int, seq:int, vals:list[12 floats]) ou None.
        vals = [r1,p1,y1, r2,p2,y2, r3,p3,y3, r4,p4,y4]
        """
        if not line:
            return None
        line = line.strip()
        if not line:
            return None

        # ignora lixo comum
        low = line.lower()
        if low.startswith("#") or "warning" in low or "error" in low:
            return None

        toks = self._split_tokens(line)
        if len(toks) != 14:
            return None

        # ts_ms e seq
        try:
            ts_ms = int(float(toks[0]))  # tolera "1234.0"
            seq = int(float(toks[1]))
        except Exception:
            return None

        vals = []
        for i in range(2, 14):
            try:
                vals.append(float(toks[i]))
            except Exception:
                return None

        if len(vals) != 12:
            return None

        return ts_ms, seq, vals

    # ========= main loop =========
    def run(self):
        self._stop = False

        while not self._stop:
            self._ensure_connected()

            if self._ser is None or not getattr(self._ser, "is_open", False):
                time.sleep(0.1)
                continue

            try:
                raw = self._ser.readline()
            except Exception:
                self._safe_close()
                time.sleep(0.1)
                continue

            if not raw:
                continue

            try:
                line = raw.decode("utf-8", errors="ignore")
            except Exception:
                continue

            parsed = self._parse_line_14(line)
            if parsed is None:
                continue

            ts_ms, seq, vals = parsed

            # detecta perda de pacotes (opcional, só log)
            if self._last_seq is not None and seq != self._last_seq + 1:
                # evita spam gigante: só reporta se salto for relevante
                print(f"[SerialImuWorker] Pacotes perdidos? esperado {self._last_seq + 1}, veio {seq}")
            self._last_seq = seq

            # timestamp em segundos baseado no ESP
            ts = ts_ms / 1000.0
            fi = int(self._latest_frame_idx)

            # vals: [r1,p1,y1,r2,p2,y2,r3,p3,y3,r4,p4,y4]
            for imu_id in (1, 2, 3, 4):
                if imu_id not in self._enabled_ids:
                    continue

                base = (imu_id - 1) * 3
                r = vals[base + 0]
                p = vals[base + 1]
                y = vals[base + 2]

                sample = ImuSample(
                    roll=float(r),
                    pitch=float(p),
                    yaw=float(y),
                    ts=float(ts),
                    frame_idx=fi
                )
                self.sample_ready.emit(imu_id, sample)

        self._safe_close()
