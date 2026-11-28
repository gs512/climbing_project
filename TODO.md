# Galvo + laser bring-up

Goal: wire the galvos so they can be driven, connect the laser, and draw a
triangle, square, circle and X on the wall.

## 1. Information needed before wiring

- [ ] Galvo drivers: straight-on photo of one board with the labels beside the small 3-pin connectors readable
- [ ] Galvo drivers: which connector the loose black/white/red pigtail plugs into
- [ ] Resistors: values on hand (design needs six 10 kΩ and two 47 kΩ; 33–56 kΩ also works with a different range)
- [ ] Op-amp: confirm the chip is marked TL084CN (14 pins)
- [ ] Power: label on the caged supply, and meter readings of the + and − rails against ground
- [ ] Laser: module label (power in mW), driver connector labels, which loose wires are the trigger input
- [ ] Finalise the pin-by-pin wiring map from the above

## 2. Wiring (everything unpowered)

- [ ] Move the DAC supply wire from ESP32 5Vin to 3V3
- [ ] Confirm SPI wires: GPIO10 → CS, GPIO11 → SDI, GPIO12 → SCK, LDAC → GND
- [ ] Reference: three 10 kΩ in series from 3V3, then one 10 kΩ to ground; reference (about 0.83 V) at the last junction
- [ ] X axis: VOA → 10 kΩ → pin 6; 47 kΩ from pin 7 to pin 6; pin 5 → reference
- [ ] Y axis: VOB → 10 kΩ → pin 2; 47 kΩ from pin 1 to pin 2; pin 3 → reference
- [ ] Op-amp power: pin 4 → +15 V, pin 11 → −15 V
- [ ] Unused op-amp sections: pin 8 → pin 9, pin 10 → ground; pin 14 → pin 13, pin 12 → ground
- [ ] One common ground: ESP32, DAC, op-amp reference ground, supply ground, driver "G"

## 3. Bring-up, in this order

- [ ] Flash the firmware (ESP32 on the Mac or on the Pi)
- [ ] DAC check with `--hold`: 0 V, 1.02 V, 2.05 V on VOA and VOB at 0, 2048, 4095
- [ ] Op-amp check, driver signal wires unplugged: about +4.7 V, −0.1 V, −4.9 V on pins 7 and 1 at 0, 2048, 4095
- [ ] Plug op-amp outputs into driver signal "+"; driver "−" and "G" to ground
- [ ] Mirror-only run: `python -m debug_scripts.shapes_test` (laser off) and watch the mirrors move
- [ ] Laser: check how the driver behaves with its trigger input open, beam blocked
- [ ] Laser trigger → GPIO18, with 10 kΩ from that line to ground; trigger ground → common ground
- [ ] Draw the shapes: `python -m debug_scripts.shapes_test --laser`

## 4. Wrap up

- [ ] Commit the firmware change and test scripts
- [ ] Update the wiring diagram to match what was built

## Later

- [ ] Web app: send a bare newline after opening the serial port, so the first command after an ESP32 boot (ARM, or worse KILL) is not swallowed
- [ ] Use the camera to check and correct projection alignment automatically
