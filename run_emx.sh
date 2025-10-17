#!/bin/bash
EMX_PATH="/hpc/Edatools/cadence/EMX20231/tools.lnx86/emx/bin/64bit/emx"
GDS_FILE="/hpc/home/junjiaru/junjia/AI_assisted/EMX_work/test_for_auto_OCTAGONAL_IND_23.work/OCTAGONAL_IND_23.gds"
INDUCTOR_NAME="OCTAGONAL_IND_23"
PROC_FILE="/hpc/home/junjiaru/junjia/setup/EMX/emxinterface/CRN28HPCplus_1P9M+ALRDL_6X1Z1U_typical.proc"
WORK_DIR="/hpc/home/junjiaru/junjia/AI_assisted/EMX_work/test_for_auto_OCTAGONAL_IND_23.work"

$EMX_PATH \
$GDS_FILE \
$INDUCTOR_NAME \
$PROC_FILE \
-e 1 -t 1 -v 0.5 --3d=* \
-p P000=S -p P001=P -p P002=TAP \
-i P000 -i P001 -i P002 \
--sweep 0 2.5e+10 --sweep-stepsize 1e+08 \
--verbose=3 --print-command-line \
--log-time-level=0 --extended-warnings \
--message-file=$WORK_DIR/emxmsg.log \
-l 1 --quasistatic --dump-connectivity --parallel=0 \
--simultaneous-frequencies=0 --recommended-memory --format=matlab -y \
$WORK_DIR/OCTAGONAL_IND_23.y \
--format=touchstone -s \
$WORK_DIR/OCTAGONAL_IND_23.s3p
