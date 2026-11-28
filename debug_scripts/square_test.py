import serial
import time
import os
import argparse

def main():
    parser = argparse.ArgumentParser(description="Send a square test command to the ESP32 laser driver.")
    parser.add_argument("--port", default=os.environ.get("LASER_SERIAL_PORT", "/dev/ttyACM0"), help="Serial port")
    parser.add_argument("--size", type=int, default=1000, help="Size of the square in DAC units (0-4095)")
    parser.add_argument("--x", type=int, default=2048, help="Center X coordinate")
    parser.add_argument("--y", type=int, default=2048, help="Center Y coordinate")
    args = parser.parse_args()

    try:
        ser = serial.Serial(args.port, 115200, timeout=1)
        print(f"Connected to {args.port}")
    except Exception as e:
        print(f"Error opening serial port: {e}")
        return

    # Give ESP time to reboot if it does on connection
    time.sleep(2)

    def send_cmd(cmd):
        print(f"Sending: {cmd}")
        ser.write((cmd + "\n").encode("ascii"))
        time.sleep(0.1)
        while ser.in_waiting:
            line = ser.readline().decode('utf-8', errors='replace').strip()
            print(f"  ESP: {line}")

    try:
        # 1. Arm the laser
        send_cmd("ARM")
        
        # 2. Send square command
        # Format: X,Y,TYPE,SZ
        send_cmd(f"{args.x},{args.y},S,{args.size}")
        
        print("Square command sent. Laser should be drawing for a few seconds.")
        time.sleep(5)
        
        # 3. Disarm
        send_cmd("DISARM")

    except KeyboardInterrupt:
        print("\nInterrupted, disarming...")
        send_cmd("DISARM")
    finally:
        ser.close()

if __name__ == "__main__":
    main()
