#!/bin/bash

set -euo pipefail

echo "This script copies all course contents to your local datafolder under ~/data"
echo "Should you need to restore anything at some point, you can re-use those archives."
echo ""
echo ""


SHAREDIR="/shares/vbdf.pilot.s3it.uzh/course_material/"
echo "Checking access to shared folder $SHAREDIR ..."
if [[ -d "$SHAREDIR" && -r "$SHAREDIR" && -x "$SHAREDIR" ]]; then
  echo "Done. Permissions OK."
else
  echo "ERROR - Access denied. Exiting."
  exit 1
fi
echo ""

DATADIR="$HOME/data/"
echo "Checking access to data folder $DATADIR ..."
if [[ -d "$DATADIR" && -r "$DATADIR" && -w "$DATADIR" && -x "$DATADIR" ]]; then
  echo "Done. Permissions OK."
else
  echo "ERROR - Access denied. Exiting."
  exit 1
fi
cp  -t $DATADIR $SHAREDIR/*.tar.gz
echo ""


echo "Extracting Archives ..."
cd $DATADIR
for f in *.tar.gz; do
  tar -xzf $f
done
echo "Done."
echo ""


echo "Moving files into the right places ..."
cd $HOME
CODEDIR=$HOME/code
mkdir -p $CODEDIR
mv $DATADIR/opencv $HOME/
mv $DATADIR/flight $CODEDIR/
mv $DATADIR/agilicious $CODEDIR/
echo "Done."
echo ""

echo "Creating symlinks to $HOME/data"
mkdir -p $HOME/data/drone_detection/dataset/train
mkdir -p $HOME/data/drone_detection/dataset/validation
rm -f $CODEDIR/flight/encoders/drone_detect_yolov5/dataset/train
rm -f $CODEDIR/flight/encoders/drone_detect_yolov5/dataset/validation
rm -f $CODEDIR/flight/encoders/drone_detect_yolov5/dataset/vids
ln -s $HOME/data/drone_detection/dataset/train $CODEDIR/flight/encoders/drone_detect_yolov5/dataset/train
ln -s $HOME/data/drone_detection/dataset/validation $CODEDIR/flight/encoders/drone_detect_yolov5/dataset/validation

mkdir -p $HOME/scratch/policies
rm -rf $CODEDIR/flight/flightmare/flightpilot/policies
ln -s $HOME/scratch/policies $CODEDIR/flight/flightmare/flightpilot/
