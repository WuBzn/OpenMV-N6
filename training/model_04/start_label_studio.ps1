# Start Label Studio (conda env yolo-env1) so it can serve the images under
# dataset/ to the review project (Local files storage). Stop it with Ctrl-C.
#   powershell -ExecutionPolicy Bypass -File .\start_label_studio.ps1
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = 'true'
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = Join-Path $PSScriptRoot 'dataset'
& "$env:USERPROFILE\anaconda3\envs\yolo-env1\Scripts\label-studio.exe" start --port 8080 --no-browser
