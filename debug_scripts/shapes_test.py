"""Bench test for the galvo + laser: draw a triangle, square, circle and X.

By default the laser stays OFF (the ESP32 is never armed), so the mirrors can
be checked on their own. Pass --laser to arm and actually draw.

    # mirrors only, laser off
    python -m debug_scripts.shapes_test

    # draw the four shapes with the laser, 3 s each
    python -m debug_scripts.shapes_test --laser

    # park the DAC at one value to measure voltages with a meter (laser off)
    python -m debug_scripts.shapes_test --hold 2048 2048
"""

import argparse
import os
import time

import serial

DAC_MAX = 4095
DAC_FULL_SCALE_V = 2.048  # MCP4822 at 1x gain, as set in the firmware
STEP_INTERVAL_S = 0.008  # must match STEP_INTERVAL_MS in ESP_driver/src/main.cpp

# Waypoints per pass, as built by the firmware for each shape
POINTS_PER_PASS = {"T": 25, "S": 25, "C": 21, "X": 24}
SHAPE_NAMES = {"T": "triangle", "S": "square", "C": "circle", "X": "X"}


def read_replies(ser):
    while ser.in_waiting:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line:
            print(f"  ESP: {line}")


def send(ser, cmd, quiet=False):
    if not quiet:
        print(f"Sending: {cmd}")
    ser.write((cmd + "\n").encode("ascii"))


def hold(ser, x, y):
    # An unknown shape letter makes the firmware write a single point and stop.
    send(ser, f"{x},{y},P,0")
    time.sleep(0.2)
    read_replies(ser)
    vx = x / DAC_MAX * DAC_FULL_SCALE_V
    vy = y / DAC_MAX * DAC_FULL_SCALE_V
    print(f"DAC parked. Expect VOA (X) = {vx:.3f} V and VOB (Y) = {vy:.3f} V against GND.")
    print("The DAC keeps this value until the next command or a reset.")


def draw_shape(ser, shape, x, y, size, seconds):
    """Repeat one shape for `seconds` by feeding the firmware queue one pass at a time."""
    pass_time = POINTS_PER_PASS[shape] * STEP_INTERVAL_S
    cmd = f"{x},{y},{shape},{size}"
    print(f"Drawing {SHAPE_NAMES[shape]} for {seconds:.1f} s: {cmd}")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        send(ser, cmd, quiet=True)
        time.sleep(pass_time)
        # Drain replies without printing every QUEUED line
        while ser.in_waiting:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if line and not line.startswith("QUEUED"):
                print(f"  ESP: {line}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=os.environ.get("LASER_SERIAL_PORT", "/dev/ttyACM0"), help="Serial port")
    parser.add_argument("--laser", action="store_true", help="Arm the laser. Without this the mirrors move with the laser off.")
    parser.add_argument("--shapes", default="T,S,C,X", help="Comma-separated shapes to draw: T, S, C, X")
    parser.add_argument("--size", type=int, default=800, help="Shape size in DAC units (0-4095)")
    parser.add_argument("--x", type=int, default=2048, help="Centre X in DAC units")
    parser.add_argument("--y", type=int, default=2048, help="Centre Y in DAC units")
    parser.add_argument("--seconds", type=float, default=3.0, help="How long to show each shape")
    parser.add_argument("--pause", type=float, default=1.0, help="Pause between shapes (laser off)")
    parser.add_argument("--hold", type=int, nargs=2, metavar=("X", "Y"), help="Park the DAC at X Y and exit (laser off)")
    args = parser.parse_args()

    shapes = [s.strip().upper() for s in args.shapes.split(",") if s.strip()]
    unknown = [s for s in shapes if s not in POINTS_PER_PASS]
    if unknown:
        parser.error(f"Unknown shape(s): {', '.join(unknown)}. Use T, S, C or X.")

    try:
        ser = serial.Serial(args.port, 115200, timeout=1)
    except serial.SerialException as exc:
        print(f"Error opening serial port: {exc}")
        return 1
    print(f"Connected to {args.port}")

    # Give the ESP32 time to reboot if opening the port reset it
    time.sleep(2)
    # The ESP32 can be holding a partial line (its own boot text echoed back by
    # the tty before the port was opened). A bare newline flushes it so the
    # first real command is not swallowed.
    ser.write(b"\n")
    time.sleep(0.2)
    ser.reset_input_buffer()

    try:
        if args.hold:
            hold(ser, *args.hold)
            return 0

        if args.laser:
            send(ser, "ARM")
            time.sleep(0.1)
            read_replies(ser)
        else:
            print("Laser stays OFF (mirror-only). Pass --laser to arm.")

        for shape in shapes:
            draw_shape(ser, shape, args.x, args.y, args.size, args.seconds)
            time.sleep(args.pause)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if not args.hold:
            # Always leave the ESP32 disarmed with an empty queue
            send(ser, "KILL")
            time.sleep(0.2)
            read_replies(ser)
        ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
