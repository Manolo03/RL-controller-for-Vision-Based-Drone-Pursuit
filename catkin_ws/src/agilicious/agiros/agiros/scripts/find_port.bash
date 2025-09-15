#!/bin/env bash

# First argument is the serial id of the port to find
if [ -z "$1" ]; then
  echo -n ""
  exit 0
fi

# Monitor USB devices
for sysdevpath in $(find /sys/bus/usb/devices/usb*/ -name dev)
do
  syspath="${sysdevpath%/dev}"
  devname="$(udevadm info -q name -p "$syspath")"
  [[ "$devname" == "bus/"* ]] && continue
  ! [[ "$devname" == "ttyUSB"* ]] && continue
  eval "$(udevadm info -q property --export -p "$syspath")"
  [[ -z "$ID_SERIAL" ]] && continue

  if [[ "$ID_SERIAL" == *"$1" ]]; then
    echo -n "/dev/$devname"
    exit 0
  fi
done

echo -n ""
exit 0
