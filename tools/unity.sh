#!/bin/sh
# unity.sh METHOD : run an editor method headless (e.g. LLImport.BuildAll); log in unity/last.log
P=$HOME/Games/REPO-LoveLive-Semibots/unity
flock $HOME/.cache/repo-lovelive/unity.lock $HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity -batchmode -nographics -quit -projectPath "$P" -buildTarget Win64 -executeMethod "$1" -logFile "$P/last.log"
rc=$?
grep -E "LLIMPORT|error CS|Exception|^Error|rror:" "$P/last.log" | sort | uniq -c | head -40
exit $rc
