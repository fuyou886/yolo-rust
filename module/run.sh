#!/system/bin/sh
# yolod launcher: pure-Rust graph inference (yolo-offline) + touch output via
# the Paradise SDK; no QNN/TFLite .so files needed any more.
set -eu
[ "$(id -u)" = 0 ] || { echo 'Root required'; exit 77; }
D=$(cd "$(dirname "$0")" && pwd)
cd "$D/bin"
export LD_LIBRARY_PATH="$D/bin"
model="$D/bin/dawan320.tflite"
mode=${1:-check}
case "$mode" in
  check) set -- --check "$model" ;;
  manual) set -- "$model" ;;
  daemon) set -- "$model" --daemon ;;
  *) echo 'usage: run.sh check|manual|daemon'; exit 2 ;;
esac
exec "$D/bin/yolod" "$@"