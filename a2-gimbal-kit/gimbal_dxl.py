#!/usr/bin/env python3
"""
gimbal_dxl.py -- servo driver for the A2 camera gimbal.

Two Dynamixel XC330-M288-T servos (model number 1240) on one half-duplex
TTL bus at 1,000,000 baud, Dynamixel Protocol 2.0, behind a CH340 USB-serial
adapter (vendor:product 1a86:7523). Servo IDs are 0 (pan) and 1 (tilt).

The servos ship in Extended Position mode (operating mode 4, multi-turn). In
that mode the firmware IGNORES the min/max position-limit registers, and
present/goal position are SIGNED 32-bit values that can leave 0..4095. So:

  * positions are always read as signed int32 here, and
  * the only travel protection is the software clamp in gimbald.py, driven
    by calibration.json.

This module only talks to the bus -- it has no idea which ID is pan vs tilt,
no idea of travel limits, and will NOT stop a servo from hitting a mechanical
stop. gimbald.py is responsible for loading calibration.json and enforcing
limits; gimbal_calibrate.py is responsible for discovering those limits by
hand. Treat this file as the dumb, low-level layer only.

Usage:
    python3 gimbal_dxl.py scan [--all-baud]   # ping only
    python3 gimbal_dxl.py info                # model, firmware, mode, temp, errors
    python3 gimbal_dxl.py read                # present position
    python3 gimbal_dxl.py move <id> <goal_tick> [--max-step N]
"""
import argparse
import glob
import sys
import time

from dynamixel_sdk import (
    PortHandler, PacketHandler, COMM_SUCCESS,
)

PROTOCOL_VERSION = 2.0
BAUDRATE = 1_000_000
EXPECTED_IDS = (0, 1)
EXPECTED_MODEL_NUMBER = 1240  # XC330-M288-T, per the manual's "info" output

# Standard Dynamixel X-series (protocol 2.0) control table addresses
# (XC330/XL330/XM430 share this layout).
ADDR_MODEL_NUMBER = 0
ADDR_FIRMWARE_VERSION = 6
ADDR_OPERATING_MODE = 11
ADDR_MAX_POSITION_LIMIT = 48
ADDR_MIN_POSITION_LIMIT = 52
ADDR_TORQUE_ENABLE = 64
ADDR_HARDWARE_ERROR = 70
ADDR_POSITION_D_GAIN = 80
ADDR_POSITION_I_GAIN = 82
ADDR_POSITION_P_GAIN = 84
ADDR_PROFILE_ACCELERATION = 108
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION = 116
ADDR_MOVING = 122
ADDR_PRESENT_POSITION = 132
ADDR_PRESENT_VOLTAGE = 144
ADDR_PRESENT_TEMPERATURE = 146

TORQUE_OFF = 0
TORQUE_ON = 1

OPERATING_MODES = {1: "velocity", 3: "position", 4: "extended-position",
                   5: "current-based-position", 16: "pwm"}

# Goal-position range accepted by the firmware in extended-position mode.
TICK_MIN = -1_048_575
TICK_MAX = 1_048_575

HW_ERROR_BITS = {0: "input-voltage", 2: "overheating", 3: "motor-encoder",
                 4: "electrical-shock", 5: "overload"}

COMMON_BAUDS = (1_000_000, 57_600, 115_200, 2_000_000, 3_000_000, 4_000_000, 9_600)


def _signed32(value):
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value & 0x80000000 else value


def find_port():
    """Prefer the stable by-id path -- ttyUSB index can move across replugs."""
    by_id = glob.glob("/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0")
    if by_id:
        return by_id[0]
    ttyusb = sorted(glob.glob("/dev/ttyUSB*"))
    if ttyusb:
        return ttyusb[0]
    raise SystemExit("No serial device found. Is the CH340 adapter plugged "
                     "into dock/host USB and wired to the gimbal bus?")


def open_bus(device=None, baudrate=BAUDRATE):
    device = device or find_port()
    port = PortHandler(device)
    packet = PacketHandler(PROTOCOL_VERSION)
    if not port.openPort():
        raise SystemExit(f"Failed to open {device}")
    if not port.setBaudRate(baudrate):
        port.closePort()
        raise SystemExit(f"Failed to set {baudrate} baud on {device}")
    # The adapter swallows the first packet after the port opens. Send one
    # throwaway DIRECTED ping (never broadcast -- broadcast ping can return
    # garbage) so the real pings below get a clean line.
    packet.ping(port, EXPECTED_IDS[0])
    time.sleep(0.05)
    return port, packet, device


def close_bus(port):
    port.closePort()


def _check(packet, comm_result, dxl_error):
    if comm_result != COMM_SUCCESS:
        raise RuntimeError(packet.getTxRxResult(comm_result))
    if dxl_error & 0x7F:  # bit 7 is the "hardware error present" alert, read it separately
        raise RuntimeError(packet.getRxPacketError(dxl_error))


def ping(port, packet, dxl_id):
    """Directed ping. Returns (model_number, comm_result, dxl_error) or None."""
    model_number, comm_result, dxl_error = packet.ping(port, dxl_id)
    if comm_result != COMM_SUCCESS:
        return None
    return model_number, comm_result, dxl_error


def read1(port, packet, dxl_id, addr):
    v, c, e = packet.read1ByteTxRx(port, dxl_id, addr)
    _check(packet, c, e)
    return v


def read2(port, packet, dxl_id, addr):
    v, c, e = packet.read2ByteTxRx(port, dxl_id, addr)
    _check(packet, c, e)
    return v


def read4(port, packet, dxl_id, addr):
    v, c, e = packet.read4ByteTxRx(port, dxl_id, addr)
    _check(packet, c, e)
    return v


def read_present_position(port, packet, dxl_id):
    """Signed position in ticks (4096 per turn; may be <0 or >4095 in mode 4)."""
    return _signed32(read4(port, packet, dxl_id, ADDR_PRESENT_POSITION))


def read_torque_enabled(port, packet, dxl_id):
    return read1(port, packet, dxl_id, ADDR_TORQUE_ENABLE) == TORQUE_ON


def read_operating_mode(port, packet, dxl_id):
    return read1(port, packet, dxl_id, ADDR_OPERATING_MODE)


def read_health(port, packet, dxl_id):
    """Temperature (C), voltage (V), decoded hardware-error flags, moving flag."""
    temp = read1(port, packet, dxl_id, ADDR_PRESENT_TEMPERATURE)
    volt = read2(port, packet, dxl_id, ADDR_PRESENT_VOLTAGE) / 10.0
    hw = read1(port, packet, dxl_id, ADDR_HARDWARE_ERROR)
    moving = bool(read1(port, packet, dxl_id, ADDR_MOVING))
    errors = [name for bit, name in HW_ERROR_BITS.items() if hw & (1 << bit)]
    return {"temp_c": temp, "voltage_v": volt, "hw_errors": errors, "moving": moving}


def set_torque(port, packet, dxl_id, enable: bool):
    c, e = packet.write1ByteTxRx(port, dxl_id, ADDR_TORQUE_ENABLE,
                                 TORQUE_ON if enable else TORQUE_OFF)
    _check(packet, c, e)


def set_profile(port, packet, dxl_id, velocity, acceleration):
    """
    Limit motion speed. velocity unit = 0.229 rev/min, acceleration unit =
    214.577 rev/min^2; 0 means UNLIMITED (the factory default -- that is the
    "slam" hazard the manual warns about). Profile registers are in RAM and
    writable with torque on.
    """
    c, e = packet.write4ByteTxRx(port, dxl_id, ADDR_PROFILE_ACCELERATION, int(acceleration))
    _check(packet, c, e)
    c, e = packet.write4ByteTxRx(port, dxl_id, ADDR_PROFILE_VELOCITY, int(velocity))
    _check(packet, c, e)


def read_position_gains(port, packet, dxl_id):
    return {"p": read2(port, packet, dxl_id, ADDR_POSITION_P_GAIN),
            "i": read2(port, packet, dxl_id, ADDR_POSITION_I_GAIN),
            "d": read2(port, packet, dxl_id, ADDR_POSITION_D_GAIN)}


def set_position_gains(port, packet, dxl_id, p=None, i=None, d=None):
    """
    Position-loop PID gains (RAM: reset to factory values at power-off).
    Kp = P/128, Ki = I/65536, Kd = D/16 per the X-series manual. A non-zero I
    removes the steady-state shortfall caused by friction / gravity.
    """
    for addr, val in ((ADDR_POSITION_P_GAIN, p), (ADDR_POSITION_I_GAIN, i), (ADDR_POSITION_D_GAIN, d)):
        if val is not None:
            if not 0 <= int(val) <= 16383:
                raise ValueError(f"gain {val} out of range 0..16383")
            c, e = packet.write2ByteTxRx(port, dxl_id, addr, int(val))
            _check(packet, c, e)


def write_goal_position(port, packet, dxl_id, tick):
    tick = max(TICK_MIN, min(TICK_MAX, int(tick)))
    # Goal position is signed int32 on the wire; the SDK wants it as unsigned.
    c, e = packet.write4ByteTxRx(port, dxl_id, ADDR_GOAL_POSITION, tick & 0xFFFFFFFF)
    _check(packet, c, e)
    return tick


def enable_torque_in_place(port, packet, dxl_id):
    """
    Turn torque on WITHOUT a jump: first set goal = present position, so the
    servo holds wherever the head is instead of snapping to a stale goal.
    """
    if read_torque_enabled(port, packet, dxl_id):
        return
    write_goal_position(port, packet, dxl_id, read_present_position(port, packet, dxl_id))
    set_torque(port, packet, dxl_id, True)


def safe_bounded_move(port, packet, dxl_id, goal_tick, max_step=40, settle_s=0.02):
    """
    Move a single servo toward goal_tick in small steps instead of one jump.
    This file has no calibration limits -- callers (gimbald.py) MUST clamp
    goal_tick to calibration.json before calling this. This function only
    protects against slamming the horn in one big jump.
    """
    goal_tick = max(TICK_MIN, min(TICK_MAX, int(goal_tick)))
    enable_torque_in_place(port, packet, dxl_id)
    pos = read_present_position(port, packet, dxl_id)
    step = max_step if goal_tick >= pos else -max_step
    while abs(goal_tick - pos) > max_step:
        pos += step
        write_goal_position(port, packet, dxl_id, pos)
        time.sleep(settle_s)
    write_goal_position(port, packet, dxl_id, goal_tick)
    return goal_tick


def cmd_scan(port, packet, quiet=False):
    found = []
    for dxl_id in range(16):  # bus supports up to 16 servos, IDs 0-15
        if ping(port, packet, dxl_id):
            found.append(dxl_id)
            if not quiet:
                print(f"  id {dxl_id}: responded")
    if quiet:
        return found
    expected = set(EXPECTED_IDS)
    seen = set(found)
    if seen == expected:
        print(f"OK: found exactly the expected IDs {sorted(expected)}")
    else:
        print(f"WARNING: expected IDs {sorted(expected)}, found {sorted(seen)}. "
              "Check wiring / power / the servo datasheet before continuing.")
    return found


def cmd_scan_all_baud(device):
    for baud in COMMON_BAUDS:
        port, packet, _ = open_bus(device, baud)
        try:
            found = cmd_scan(port, packet, quiet=True)
        finally:
            close_bus(port)
        print(f"  {baud:>9} baud: {found if found else 'nothing'}")


def cmd_info(port, packet):
    for dxl_id in EXPECTED_IDS:
        result = ping(port, packet, dxl_id)
        if not result:
            print(f"  id {dxl_id}: NO RESPONSE")
            continue
        model_number, _, _ = result
        flag = "OK" if model_number == EXPECTED_MODEL_NUMBER else "UNEXPECTED MODEL"
        fw = read1(port, packet, dxl_id, ADDR_FIRMWARE_VERSION)
        mode = read_operating_mode(port, packet, dxl_id)
        torque = read_torque_enabled(port, packet, dxl_id)
        h = read_health(port, packet, dxl_id)
        print(f"  id {dxl_id}: model {model_number} ({flag}, expected {EXPECTED_MODEL_NUMBER}), "
              f"fw {fw}, mode {mode} ({OPERATING_MODES.get(mode, '?')}), "
              f"torque {'on' if torque else 'off'}, {h['temp_c']} C, {h['voltage_v']:.1f} V, "
              f"hw_errors={h['hw_errors'] or 'none'}")


def cmd_read(port, packet):
    for dxl_id in EXPECTED_IDS:
        try:
            pos = read_present_position(port, packet, dxl_id)
            print(f"  id {dxl_id}: present_position = {pos} ticks")
        except RuntimeError as exc:
            print(f"  id {dxl_id}: read failed ({exc})")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["scan", "info", "read", "move"])
    parser.add_argument("args", nargs="*", help="for move: <id> <goal_tick>")
    parser.add_argument("--port", default=None, help="serial device override")
    parser.add_argument("--max-step", type=int, default=40)
    parser.add_argument("--all-baud", action="store_true",
                        help="scan: try common baud rates, not just 1 Mbaud")
    ns = parser.parse_args()

    if ns.action == "scan" and ns.all_baud:
        cmd_scan_all_baud(ns.port)
        return 0

    port, packet, device = open_bus(ns.port)
    print(f"Bus open on {device} at {BAUDRATE} baud, protocol {PROTOCOL_VERSION}")
    try:
        if ns.action == "scan":
            cmd_scan(port, packet)
        elif ns.action == "info":
            cmd_info(port, packet)
        elif ns.action == "read":
            cmd_read(port, packet)
        elif ns.action == "move":
            if len(ns.args) != 2:
                parser.error("move requires <id> <goal_tick>")
            dxl_id, goal_tick = int(ns.args[0]), int(ns.args[1])
            print("NOTE: this is the raw, unclamped mover -- gimbald.py enforces "
                  "calibration limits. Keep a hand near the head.")
            final = safe_bounded_move(port, packet, dxl_id, goal_tick, ns.max_step)
            print(f"  id {dxl_id}: moved to {final} ticks")
    finally:
        close_bus(port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
