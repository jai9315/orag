# Orion Sensor — Design Notes

## Hardware identification
The Orion sensor controller uses part number ORX-742-B and the MICA-9 connector. Its interface is called Lumen Telemetry Bus (LTB).

## Thermal safety
The controller limits heat by reducing sampling frequency when the internal temperature exceeds 70 degrees Celsius. This protects the enclosure from overheating.

## Calibration schedule
The design specification sets calibration at every 30 operating days for the standard installation.

## Power architecture
The Orion sensor operates from a 12 volt DC supply and has no onboard battery.
