"""Android USB/ADB device connection manager."""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional


class DeviceManager:
    """Detects ADB/scrcpy availability and manages explicit USB device selection."""

    def __init__(self) -> None:
        self.selected_serial: Optional[str] = None
        self.last_error: Optional[str] = None

    def adb_available(self) -> bool:
        return shutil.which("adb") is not None

    def scrcpy_available(self) -> bool:
        return shutil.which("scrcpy") is not None

    def adb_version(self) -> Optional[str]:
        if not self.adb_available():
            return None
        try:
            out = subprocess.check_output(["adb", "version"], text=True, timeout=3)
            return out.splitlines()[0].strip() if out else None
        except Exception:
            return None

    def list_devices(self) -> List[Dict[str, Any]]:
        if not self.adb_available():
            return []
        try:
            out = subprocess.check_output(["adb", "devices", "-l"], text=True, timeout=4)
        except Exception as exc:
            self.last_error = str(exc)
            return []

        devices: List[Dict[str, Any]] = []
        for line in out.splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            serial = parts[0]
            state = parts[1] if len(parts) > 1 else "unknown"
            model_match = re.search(r"model:(\S+)", line)
            devices.append(
                {
                    "serial": serial,
                    "state": state,
                    "authorized": state == "device",
                    "model": model_match.group(1) if model_match else serial,
                    "raw": line,
                }
            )
        return devices

    def get_resolution(self, serial: str) -> Optional[str]:
        if not self.adb_available():
            return None
        try:
            out = subprocess.check_output(
                ["adb", "-s", serial, "shell", "wm", "size"], text=True, timeout=3
            )
            m = re.search(r"(\d+x\d+)", out)
            return m.group(1) if m else out.strip()
        except Exception:
            return None

    def connect(self, serial: Optional[str] = None) -> Dict[str, Any]:
        if not self.adb_available():
            self.last_error = "ADB is not installed or not on PATH."
            return self.status()

        devices = self.list_devices()
        if not devices:
            self.selected_serial = None
            self.last_error = "No Android device connected via USB."
            return self.status()

        if serial:
            match = next((d for d in devices if d["serial"] == serial), None)
            if not match:
                self.last_error = f"Device {serial} not found."
                return self.status()
            if not match["authorized"]:
                self.selected_serial = None
                self.last_error = f"Device {serial} is {match['state']} (not authorized)."
                return self.status()
            self.selected_serial = serial
            self.last_error = None
            return self.status()

        authorized = [d for d in devices if d["authorized"]]
        if len(authorized) > 1:
            self.selected_serial = None
            self.last_error = "Multiple authorized devices connected; select a serial explicitly."
            return self.status()
        if len(authorized) == 1:
            self.selected_serial = authorized[0]["serial"]
            self.last_error = None
            return self.status()

        self.selected_serial = None
        self.last_error = f"Device state is '{devices[0]['state']}'; authorize USB debugging on phone."
        return self.status()

    def disconnect(self) -> Dict[str, Any]:
        self.selected_serial = None
        self.last_error = None
        return self.status()

    def status(self) -> Dict[str, Any]:
        adb_ok = self.adb_available()
        scrcpy_ok = self.scrcpy_available()
        devices = self.list_devices() if adb_ok else []

        selected = None
        if self.selected_serial:
            selected = next((d for d in devices if d["serial"] == self.selected_serial), None)
            if not selected or not selected["authorized"]:
                self.selected_serial = None
                selected = None

        if not adb_ok:
            conn_state = "ADB_NOT_INSTALLED"
        elif selected:
            conn_state = "CONNECTED"
        elif any(d["state"] == "unauthorized" for d in devices):
            conn_state = "UNAUTHORIZED"
        elif any(d["state"] == "offline" for d in devices):
            conn_state = "OFFLINE"
        elif len([d for d in devices if d["authorized"]]) > 1:
            conn_state = "MULTIPLE_DEVICES"
        else:
            conn_state = "DISCONNECTED"

        return {
            "connected": conn_state == "CONNECTED",
            "connection_state": conn_state,
            "adb_available": adb_ok,
            "adb_version": self.adb_version(),
            "scrcpy_available": scrcpy_ok,
            "selected_serial": self.selected_serial,
            "device_name": selected["model"] if selected else None,
            "resolution": self.get_resolution(self.selected_serial) if selected else None,
            "devices": devices,
            "error": self.last_error,
        }
