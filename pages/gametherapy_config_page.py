# pages/gametherapy_config_page.py
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QComboBox, QDoubleSpinBox, QSpinBox
)

from models.data_models import ANGLE_DEFS


@dataclass
class GameTherapyRule:
    joint: str
    algorithm: str                  # "IMU only" | "Vision only" | "Fusion ESKF" | "Fusion Complementary"
    target_angle_deg: float
    condition_type: str             # "Event" | "Time"
    hold_seconds: int               # used only when condition_type == "Time"
    key: str                        # "A".."Z", "UP", "DOWN", "LEFT", "RIGHT", "TAB", "ENTER", "BACKSPACE"


class RuleRow(QWidget):
    def __init__(self, joints: List[str], parent=None):
        super().__init__(parent)
        self._saved: bool = False

        layout = QHBoxLayout(self)
        layout.setSpacing(8)

        # Joint/member
        layout.addWidget(QLabel("Member:"))
        self.cmb_joint = QComboBox()
        self.cmb_joint.addItems(joints)
        self.cmb_joint.setMinimumWidth(160)
        layout.addWidget(self.cmb_joint)

        # Algorithm
        layout.addWidget(QLabel("Algorithm:"))
        self.cmb_algo = QComboBox()
        self.cmb_algo.addItems(["IMU only", "Vision only", "Fusion ESKF", "Fusion Complementary"])
        self.cmb_algo.setMinimumWidth(160)
        layout.addWidget(self.cmb_algo)

        # Target angle
        layout.addWidget(QLabel("Target (deg):"))
        self.sp_angle = QDoubleSpinBox()
        self.sp_angle.setRange(-180.0, 180.0)
        self.sp_angle.setDecimals(1)
        self.sp_angle.setSingleStep(1.0)
        self.sp_angle.setValue(45.0)
        self.sp_angle.setFixedWidth(90)
        layout.addWidget(self.sp_angle)

        # Condition type
        layout.addWidget(QLabel("Condition:"))
        self.cmb_cond = QComboBox()
        self.cmb_cond.addItems(["Event", "Time"])
        self.cmb_cond.currentTextChanged.connect(self._on_cond_changed)
        self.cmb_cond.setFixedWidth(85)
        layout.addWidget(self.cmb_cond)

        # Seconds (visible only if Time)
        self.lbl_sec = QLabel("Seconds:")
        self.sp_sec = QSpinBox()
        self.sp_sec.setRange(1, 60)
        self.sp_sec.setValue(2)
        self.sp_sec.setFixedWidth(70)

        layout.addWidget(self.lbl_sec)
        layout.addWidget(self.sp_sec)

        # Key
        layout.addWidget(QLabel("Key:"))
        self.cmb_key = QComboBox()
        keys = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["UP", "DOWN", "LEFT", "RIGHT", "TAB", "ENTER", "BACKSPACE"]
        self.cmb_key.addItems(keys)
        self.cmb_key.setFixedWidth(120)
        layout.addWidget(self.cmb_key)

        # Save
        self.btn_save = QPushButton("Save rule")
        self.btn_save.clicked.connect(self._save)
        self.btn_save.setFixedWidth(95)
        layout.addWidget(self.btn_save)

        # Status
        self.lbl_state = QLabel("Not saved")
        self.lbl_state.setStyleSheet("color:#CFCFCF; font-weight:700;")
        layout.addWidget(self.lbl_state, 1)

        layout.addStretch()

        self._on_cond_changed(self.cmb_cond.currentText())

    def _on_cond_changed(self, txt: str):
        is_time = (txt.strip().lower() == "time")
        self.lbl_sec.setVisible(is_time)
        self.sp_sec.setVisible(is_time)

    def _save(self):
        self._saved = True
        self.lbl_state.setText("Saved")
        self.lbl_state.setStyleSheet("color:#9BE29B; font-weight:800;")

    def is_saved(self) -> bool:
        return self._saved

    def to_rule(self) -> GameTherapyRule:
        cond = self.cmb_cond.currentText().strip()
        secs = int(self.sp_sec.value()) if cond.lower() == "time" else 0
        return GameTherapyRule(
            joint=self.cmb_joint.currentText().strip(),
            algorithm=self.cmb_algo.currentText().strip(),
            target_angle_deg=float(self.sp_angle.value()),
            condition_type=cond,
            hold_seconds=secs,
            key=self.cmb_key.currentText().strip().upper()
        )

    def load_rule(self, rule: GameTherapyRule):
        self.cmb_joint.setCurrentText(rule.joint)
        self.cmb_algo.setCurrentText(rule.algorithm)
        self.sp_angle.setValue(float(rule.target_angle_deg))
        self.cmb_cond.setCurrentText(rule.condition_type)
        self.sp_sec.setValue(int(rule.hold_seconds or 1))
        self.cmb_key.setCurrentText(rule.key.upper())
        self._saved = True
        self.lbl_state.setText("Saved")
        self.lbl_state.setStyleSheet("color:#9BE29B; font-weight:800;")


class GameTherapyConfigPage(QWidget):
    """
    A configuration page for specialists to define up to 10 rule-based virtual-keyboard triggers.
    """
    MAX_RULES = 10

    def __init__(self, controller):
        super().__init__()
        self.controller = controller

        self._rows: List[RuleRow] = []
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("GameTherapy Config — Virtual Keyboard Rules")
        title.setStyleSheet("font-weight: 900; font-size: 16px;")
        header.addWidget(title, 1)

        self.btn_add = QPushButton("Add rule")
        self.btn_add.clicked.connect(self.add_rule)
        header.addWidget(self.btn_add)

        self.lbl_info = QLabel("Rules: 0 / 10")
        self.lbl_info.setStyleSheet("color:#CFCFCF; font-weight:800;")
        header.addWidget(self.lbl_info)

        header.addStretch()
        root.addLayout(header)

        # container
        self.box = QGroupBox("Rule list")
        self.v_rules = QVBoxLayout(self.box)
        self.v_rules.setSpacing(6)
        root.addWidget(self.box, 1)

        # hint
        hint = QLabel(
            "Each rule triggers a key press when its condition is satisfied. "
            "Use 'Event' for threshold events or 'Time' to require holding the condition."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#CFCFCF;")
        root.addWidget(hint)

        self._refresh_ui()

    def _refresh_ui(self):
        self.lbl_info.setText(f"Rules: {len(self._rows)} / {self.MAX_RULES}")
        self.btn_add.setEnabled(len(self._rows) < self.MAX_RULES)

    def add_rule(self):
        if len(self._rows) >= self.MAX_RULES:
            return

        joints = [name for (name, _, _) in ANGLE_DEFS]
        if not joints:
            joints = ["—"]

        row = RuleRow(joints=joints)
        self._rows.append(row)
        self.v_rules.addWidget(row)
        self._refresh_ui()

    def get_rules(self) -> List[Dict[str, Any]]:
        """
        Returns ONLY saved rules (as dicts) for persistence.
        """
        out: List[Dict[str, Any]] = []
        for r in self._rows:
            if r.is_saved():
                out.append(asdict(r.to_rule()))
        return out

    def load_rules(self, rules: List[Dict[str, Any]]):
        """
        Restore rules from persisted config.
        """
        # clear existing rows
        for r in self._rows:
            r.setParent(None)
        self._rows.clear()

        # rebuild
        joints = [name for (name, _, _) in ANGLE_DEFS]
        if not joints:
            joints = ["—"]

        for d in (rules or [])[: self.MAX_RULES]:
            row = RuleRow(joints=joints)
            row.load_rule(GameTherapyRule(**d))
            self._rows.append(row)
            self.v_rules.addWidget(row)

        self._refresh_ui()
