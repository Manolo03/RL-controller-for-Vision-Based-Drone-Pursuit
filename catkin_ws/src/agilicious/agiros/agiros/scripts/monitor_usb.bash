#!/bin/bash

# Monitor USB devices
last_dev=()
last_serial=()

while :
do

  curr_dev=( )
  curr_serial=( )

  for sysdevpath in $(find /sys/bus/usb/devices/usb*/ -name dev)
  do
    syspath="${sysdevpath%/dev}"
    devname="$(udevadm info -q name -p "$syspath")"
    [[ "$devname" == "bus/"* ]] && continue
    ! [[ "$devname" == "ttyUSB"* ]] && continue
    eval "$(udevadm info -q property --export -p "$syspath")"
    [[ -z "$ID_SERIAL" ]] && continue
    curr_dev+=("/dev/$devname")
    curr_serial+=("$ID_SERIAL")

    # Display new USB device
    if [[ ! " ${last_serial[*]} " =~ " $ID_SERIAL " ]]; then
      echo "New USB device detected: /dev/$devname - $ID_SERIAL"
    fi
  done

  # Display removed USB device
  for i in "${!last_serial[@]}"; do
    if [[ ! " ${curr_serial[*]} " =~ " ${last_serial[$i]} " ]]; then
      echo "USB device removed: ${last_dev[$i]} - ${last_serial[$i]}"
    fi
  done

  last_dev=("${curr_dev[@]}")
  last_serial=("${curr_serial[@]}")
  sleep 1
done
