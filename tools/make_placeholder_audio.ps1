# Generates clearly labelled PLACEHOLDER dialogue audio with the Windows speech voice.
# Replace the WAV files with licensed recordings before any public or commercial use.
param(
    [string]$OutDir = (Join-Path $PSScriptRoot "..\frontend\public\audio")
)

Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$lines = @(
    @{ File = "rajini_baba.wav"; Text = "Naan oru thadava mudivu pannitten na... adhu naan sonna sariyaanaalum sari... thappaa irundhaalum sari... naan sonnadhu dhaan final!" },
    @{ File = "ajith_dance_pose.wav"; Text = "Vilayadu... Mankatha!" },
    @{ File = "kamal_eye_circle.wav"; Text = "En kannu venumna... kettiyaamey?" },
    @{ File = "vijay_thuppakki_neck_tilt.wav"; Text = "I am waiting." }
)

foreach ($line in $lines) {
    $path = Join-Path $OutDir $line.File
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $voice = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like "en-US" } | Select-Object -First 1
    if ($voice) { $synth.SelectVoice($voice.VoiceInfo.Name) }
    $synth.Rate = -1
    $synth.Volume = 100
    $synth.SetOutputToWaveFile($path)
    $synth.Speak($line.Text)
    $synth.SetOutputToNull()
    $synth.Dispose()
    Write-Host "Wrote $path"
}
