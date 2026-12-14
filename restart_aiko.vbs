' Cleanly restarts Aiko 24/7 on the interactive desktop (useful once when enabling OTA auto-update).
Option Explicit

Dim fso, shell, rootDir, wmi, procs, p
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
rootDir = fso.GetParentFolderName(WScript.ScriptFullName)

Set wmi = GetObject("winmgmts:\\.\root\cimv2")
Set procs = wmi.ExecQuery("SELECT * FROM Win32_Process WHERE Name='pythonw.exe' OR Name='python.exe'")
For Each p In procs
    If Not IsNull(p.CommandLine) Then
        If InStr(LCase(p.CommandLine), "desktop_main.py") > 0 Then
            p.Terminate()
        End If
    End If
Next

WScript.Sleep 600
shell.CurrentDirectory = rootDir
shell.Run """" & rootDir & "\start_aiko_247.vbs""", 0, False
