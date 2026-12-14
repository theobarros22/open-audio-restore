param(
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+(-[a-z]+\.\d+)?$')][string] $Version,
    [Parameter(Mandatory)][string] $OutputDir,
    [Parameter(Mandatory)][string] $InnoCompiler
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$studio = Join-Path $repo 'studio.py'
$output = (New-Item -ItemType Directory -Path $OutputDir -Force).FullName
$work = (New-Item -ItemType Directory -Path (Join-Path $output ("build-" + [guid]::NewGuid()))).FullName
# PyInstaller needs the spec and entry script on the same drive on Windows.
$spec = (New-Item -ItemType Directory -Path (Join-Path $repo 'test-output/windows-spec') -Force).FullName
$dist = Join-Path $work 'dist'

& py -3.13 -c "import struct,sys; assert sys.platform == 'win32' and struct.calcsize('P') == 8"
if ($LASTEXITCODE -ne 0) { throw 'Windows x64 Python 3.13 is required.' }
& py -3.13 -c "import onnxruntime"
if ($LASTEXITCODE -ne 0) { throw 'onnxruntime is required for the bundled voice model (py -3.13 -m pip install onnxruntime).' }
# Fetch the pinned DeepFilterNet3 release and verify its SHA-256 before bundling it.
$models = Join-Path $work 'models'
& py -3.13 (Join-Path $PSScriptRoot '../fetch_models.py') --dest $models --model deepfilternet3-cpu
if ($LASTEXITCODE -ne 0) { throw 'Could not fetch or verify the DeepFilterNet3 model.' }

& py -3.13 -m PyInstaller --onedir --windowed --noupx --name OpenAudioRestore `
    --distpath $dist --workpath (Join-Path $work 'pyinstaller') --specpath $spec `
    --hidden-import oar.backends.deepfilternet --hidden-import onnxruntime `
    --collect-binaries onnxruntime --exclude-module torch $studio
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed.' }

$bundle = Join-Path $dist 'OpenAudioRestore'
New-Item -ItemType Directory -Path (Join-Path $bundle 'models') -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $models 'DeepFilterNet3_onnx.tar.gz') -Destination (Join-Path $bundle 'models')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'DEEPFILTERNET-LICENSE.txt') -Destination $bundle
$ortRoot = & py -3.13 -c "import pathlib, onnxruntime; print(pathlib.Path(onnxruntime.__file__).parent)"
$ortNotices = @((Join-Path $ortRoot 'LICENSE'), (Join-Path $ortRoot 'ThirdPartyNotices.txt'))
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $ortNotices[0]) -or -not (Test-Path -LiteralPath $ortNotices[1])) {
    throw 'Could not locate the onnxruntime license files.'
}
Copy-Item -LiteralPath $ortNotices[0] -Destination (Join-Path $bundle 'ONNXRUNTIME-LICENSE.txt')
Copy-Item -LiteralPath $ortNotices[1] -Destination (Join-Path $bundle 'ONNXRUNTIME-THIRD-PARTY-NOTICES.txt')
Copy-Item -LiteralPath (Join-Path $repo 'LICENSE') -Destination (Join-Path $bundle 'LICENSE.txt')
$pythonRoot = & py -3.13 -c "import sys; print(sys.base_prefix)"
if ($LASTEXITCODE -ne 0) { throw 'Could not resolve the bundled Python installation.' }
Copy-Item -LiteralPath (Join-Path $pythonRoot 'LICENSE.txt') -Destination (Join-Path $bundle 'PYTHON-LICENSE.txt')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'runtime-notices.txt') -Destination $bundle
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'TCL-LICENSE.txt') -Destination $bundle
$numpyLicense = & py -3.13 -c @'
import importlib.metadata as metadata
dist = metadata.distribution('numpy')
suffixes = ('dist-info/LICENSE.txt', 'dist-info/licenses/LICENSE.txt')
print(next(str(dist.locate_file(f)) for f in dist.files if str(f).replace('\\', '/').endswith(suffixes)))
'@
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $numpyLicense)) { throw 'Could not locate the numpy license file.' }
Copy-Item -LiteralPath $numpyLicense -Destination (Join-Path $bundle 'NUMPY-LICENSE.txt')
$tkLicense = Join-Path $pythonRoot 'tcl/tk8.6/license.terms'
if (Test-Path -LiteralPath $tkLicense) {
    Copy-Item -LiteralPath $tkLicense -Destination (Join-Path $bundle 'TK-LICENSE.txt')
}

& $InnoCompiler "/DAppVersion=$Version" "/DBundleDir=$bundle" "/DReleaseDir=$output" (Join-Path $PSScriptRoot 'setup.iss')
if ($LASTEXITCODE -ne 0) { throw 'Installer compilation failed.' }
$name = "OpenAudioRestore-$Version-windows-x64-setup.exe"
$installer = Join-Path $output $name
$hash = & py -3.13 -c @'
import hashlib
import sys

with open(sys.argv[1], 'rb') as stream:
    print(hashlib.file_digest(stream, 'sha256').hexdigest())
'@ $installer
if ($LASTEXITCODE -ne 0) { throw 'Could not calculate the installer checksum.' }
"$hash *$name" | Set-Content -LiteralPath (Join-Path $output 'SHA256SUMS.txt') -Encoding ascii
Write-Output $installer
