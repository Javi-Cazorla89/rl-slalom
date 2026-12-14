#!/bin/zsh
set -e
cd "${0:A:h}"
if [[ -f /opt/homebrew/Caskroom/miniconda/base/etc/profile.d/conda.sh ]]; then
    source /opt/homebrew/Caskroom/miniconda/base/etc/profile.d/conda.sh
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate rl-cw
date
pmset -g batt
echo
python sign_queue.py status
python overnight.py status
python follow_queue.py status
echo
for stage in hopper pilots overnight follow_queue sign_queue; do
    if [[ -f "work/$stage.log" ]]; then
        echo "Latest $stage output"
        tail -n 3 "work/$stage.log"
    fi
    if [[ -s "work/$stage.err" ]] && grep -q 'Traceback' "work/$stage.err"; then
        tail -n 10 "work/$stage.err"
    fi
done
echo
launchctl list | grep 'local.slalom' || true
