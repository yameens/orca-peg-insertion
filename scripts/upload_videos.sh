#!/bin/bash
# Export MP4s for all sessions and upload them to the GitHub Release "videos-v1".
WS="$(cd "$(dirname "$0")/.." && pwd)"; cd "$WS"
export PATH="$HOME/.local/bin:$PATH"; source "$HOME/handcontrol-venv/bin/activate"
python scripts/export_videos.py data/demos/session_20261211_151845 data/demos/session_20261211_150133_OLD_CAMERA_ANGLE --out data/videos_mp4 2>&1 | grep -v "ZED\]"
du -sh data/videos_mp4
gh release view videos-v1 --repo yameens/orca-peg-insertion >/dev/null 2>&1 || \
  gh release create videos-v1 --repo yameens/orca-peg-insertion --title "Demo videos (ZED left, 640x360, 15 fps)" \
    --notes "One MP4 per recorded teleop episode. Name: <session>__ep_NNN__<outcome>.mp4. session_20261211_151845 = training set (41 success / 27 fail); *_OLD_CAMERA_ANGLE = 5 earlier episodes, different camera angle. Full-quality stereo SVO2 stays on the robot PC."
gh release upload videos-v1 data/videos_mp4/*.mp4 --repo yameens/orca-peg-insertion --clobber && echo "VIDEOS UPLOADED"
