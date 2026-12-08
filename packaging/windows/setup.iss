#ifndef AppVersion
  #error AppVersion must be supplied by build.ps1
#endif
#ifndef BundleDir
  #error BundleDir must be supplied by build.ps1
#endif
#ifndef ReleaseDir
  #error ReleaseDir must be supplied by build.ps1
#endif

[Setup]
AppId={{BA9C3B26-F216-4EC9-A588-1C4F6FDDADBC}
AppName=Open Audio Restore
AppVersion={#AppVersion}
AppPublisher=Open Audio Restore
AppPublisherURL=https://github.com/theobarros22/open-audio-restore
DefaultDirName={localappdata}\Programs\Open Audio Restore
DefaultGroupName=Open Audio Restore
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#ReleaseDir}
OutputBaseFilename=OpenAudioRestore-{#AppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\OpenAudioRestore.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "ptbr"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Open Audio Restore"; Filename: "{app}\OpenAudioRestore.exe"; WorkingDir: "{app}"

[Run]
Filename: "{app}\OpenAudioRestore.exe"; Description: "{cm:LaunchProgram,Open Audio Restore}"; Flags: nowait postinstall skipifsilent
