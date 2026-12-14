' Silent 24/7 background launcher for Aiko (no black console window).
Option Explicit

Dim fso, shell, rootDir, pywPath, uvPath, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

rootDir = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = rootDir

pywPath = rootDir & "\.venv\Scripts\pythonw.exe"
uvPath = shell.ExpandEnvironmentStrings("%USERPROFILE%") & "\.local\bin\uv.exe"

If fso.FileExists(pywPath) Then
    cmd = """" & pywPath & """ """ & rootDir & "\desktop_main.py"""
    shell.Run cmd, 0, False
ElseIf fso.FileExists(uvPath) Then
    cmd = """" & uvPath & """ run --project """ & rootDir & """ python """ & rootDir & "\desktop_main.py"""
    shell.Run cmd, 0, False
Else
    MsgBox "Python environment (.venv) or uv was not found. Please run restore_aiko.ps1 once to set up Aiko!", 48, "Aiko 24/7 Setup Needed"
End If
