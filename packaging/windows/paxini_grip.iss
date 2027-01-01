; Paxini Grip — Standalone Windows x64 Installer (Inno Setup 6)
;
; Per-user installation to {localappdata}\Programs\Paxini Grip
; PrivilegesRequired=lowest -> ZERO Windows UAC administrator prompt required!
;
; Build via:
;   python packaging/windows/build_standalone_windows.py --out dist/windows-standalone
; Or directly:
;   ISCC.exe /DMyAppVersion=0.1.0 /DMyAppSha7=<sha7> /DMySourceDir=<stage> /DMyOutputDir=<out> packaging/windows/paxini_grip.iss

#ifndef MyAppName
  #define MyAppName "Paxini Grip"
#endif
#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif
#ifndef MyAppSha7
  #define MyAppSha7 "unknown"
#endif
#ifndef MyAppPublisher
  #define MyAppPublisher "Paxini Grip Project"
#endif
#ifndef MySourceDir
  #define MySourceDir "..\..\dist\windows-standalone\work\stage"
#endif
#ifndef MyOutputDir
  #define MyOutputDir "..\..\dist\windows-standalone"
#endif
#ifndef MyOutputBaseFilename
  #define MyOutputBaseFilename "Paxini-Grip-Setup-" + MyAppVersion + "-" + MyAppSha7 + "-win64"
#endif
#ifndef MyIconFile
  #define MyIconFile MySourceDir + "\resources\PaxiniGrip.ico"
#endif

[Setup]
AppId={{8C9E5E3D-4D39-4E3D-9B7A-6D8E4A0B19C4}
AppName={#MyAppName}
AppVersion={#MyAppVersion}-{#MyAppSha7}
AppVerName={#MyAppName} {#MyAppVersion} ({#MyAppSha7})
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\Paxini Grip
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
; Zero-UAC per-user install for standard factory worker Windows accounts.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#MyOutputDir}
OutputBaseFilename={#MyOutputBaseFilename}
SetupIconFile={#MyIconFile}
UninstallDisplayIcon={app}\PaxiniGrip.exe
UninstallDisplayName={#MyAppName} {#MyAppVersion}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
DisableReadyPage=no
ChangesEnvironment=no
CloseApplications=yes
RestartApplications=no
; Preserve worker data in {localappdata}\PaxiniGrip across upgrades and uninstalls.
AllowNoIcons=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\PaxiniGrip.exe"; IconFilename: "{app}\resources\PaxiniGrip.ico"; Comment: "Launch Paxini Grip Worker Mode (zero terminal)"
Name: "{group}\Panduan Cepat Pekerja (Bahasa Indonesia)"; Filename: "{app}\resources\quick_start\Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf"; Check: FileExists(ExpandConstant('{app}\resources\quick_start\Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf'))
Name: "{group}\Worker Quick-Start Guide (EN - ZH - BM)"; Filename: "{app}\resources\quick_start\Paxini-Grip-Worker-Quick-Start.html"; Check: FileExists(ExpandConstant('{app}\resources\quick_start\Paxini-Grip-Worker-Quick-Start.html'))
Name: "{group}\Admin Provisioning Guide"; Filename: "{app}\resources\ADMIN_PROVISIONING.md"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#MyAppName}"; Filename: "{app}\PaxiniGrip.exe"; IconFilename: "{app}\resources\PaxiniGrip.ico"; Tasks: desktopicon; Comment: "Launch Paxini Grip Worker Mode (zero terminal)"

[Run]
Filename: "{app}\PaxiniGrip.exe"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Clean up any transient bytecode or runtime files inside {app}, never touching {localappdata}\PaxiniGrip.
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\resources"

[Code]
function GetUninstallString(): String;
var
  sUnInstPath: String;
  sUnInstallString: String;
begin
  sUnInstPath := 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{8C9E5E3D-4D39-4E3D-9B7A-6D8E4A0B19C4}_is1';
  sUnInstallString := '';
  if not RegQueryStringValue(HKCU, sUnInstPath, 'UninstallString', sUnInstallString) then
    RegQueryStringValue(HKLM, sUnInstPath, 'UninstallString', sUnInstallString);
  if sUnInstallString = '' then
  begin
    if FileExists(ExpandConstant('{localappdata}\Programs\Paxini Grip\unins000.exe')) then
      sUnInstallString := ExpandConstant('{localappdata}\Programs\Paxini Grip\unins000.exe');
  end;
  Result := sUnInstallString;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  sUnInstallString: String;
  iResultCode: Integer;
begin
  Result := '';
  { Stop any running Paxini Grip background processes before uninstalling/upgrading }
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM pythonw.exe /IM rerun.exe', '', SW_HIDE, ewWaitUntilTerminated, iResultCode);
  { Force clean uninstall of any previous Paxini Grip version (preserves %LOCALAPPDATA%\PaxiniGrip worker data) }
  sUnInstallString := RemoveQuotes(GetUninstallString());
  if (sUnInstallString <> '') and FileExists(sUnInstallString) then
  begin
    Exec(sUnInstallString, '/VERYSILENT /NORESTART /SUPPRESSMSGBOXES', '', SW_HIDE, ewWaitUntilTerminated, iResultCode);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  sSrcProv: String;
  sHomeDir: String;
  sDstProv: String;
  sDownloadsProv: String;
  sCliExe: String;
  bHasProv: Boolean;
  iResultCode: Integer;
begin
  if CurStep = ssPostInstall then
  begin
    sHomeDir := ExpandConstant('{localappdata}\PaxiniGrip');
    sSrcProv := ExpandConstant('{src}\paxini_provision.json');
    sDstProv := sHomeDir + '\paxini_provision.json';
    sDownloadsProv := ExpandConstant('{%USERPROFILE}\Downloads\paxini_provision.json');
    bHasProv := False;
    if FileExists(sSrcProv) then
    begin
      ForceDirectories(sHomeDir);
      if FileCopy(sSrcProv, sDstProv, False) then
      begin
        DeleteFile(sSrcProv);
        bHasProv := True;
      end;
    end;
    if FileExists(sDstProv) or FileExists(sDownloadsProv) then
      bHasProv := True;
    sCliExe := ExpandConstant('{app}\PaxiniGripCLI.exe');
    if FileExists(sCliExe) then
    begin
      if bHasProv then
      begin
        { Import one-time paxini_provision.json, provision/restore approved schedule, delete drop file, and flush queued shifts }
        Exec(sCliExe, 'worker-sync', '', SW_HIDE, ewWaitUntilTerminated, iResultCode);
      end
      else
      begin
        { Provision or restore approved batch_tasks.json on fresh install and upgrade without clobbering existing progress }
        Exec(sCliExe, '--print-effective-config', '', SW_HIDE, ewWaitUntilTerminated, iResultCode);
      end;
    end;
  end;
end;
