#!/bin/bash
set -eu

label=com.macjutsu.super
service="system/$label"
plist="/Library/LaunchDaemons/$label.plist"
notifier='^/Library/Management/super/IBM Notifier\.app/'

case "${1:-status}" in
  pause)
    sudo launchctl disable "$service"
    if sudo launchctl print "$service" >/dev/null 2>&1; then
      sudo launchctl bootout "$service"
    fi
    if sudo pgrep -f "$notifier" >/dev/null; then
      sudo pkill -TERM -f "$notifier"
    fi
    ;;
  resume)
    sudo launchctl enable "$service"
    if ! sudo launchctl print "$service" >/dev/null 2>&1; then
      sudo launchctl bootstrap system "$plist"
    fi
    ;;
  status)
    sudo launchctl print-disabled system | grep -F "$label" || true
    if sudo launchctl print "$service" >/dev/null 2>&1; then
      echo "SUPER is loaded."
    else
      echo "SUPER is not loaded."
    fi
    ;;
  *)
    echo "Usage: bash $0 [pause|resume|status]" >&2
    exit 2
    ;;
esac
