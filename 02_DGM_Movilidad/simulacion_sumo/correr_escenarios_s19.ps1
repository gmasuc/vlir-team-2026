# Escenarios, robustez y finalistas repetidos con la red S19 (09-12-2026; pedido de Pedro: «avanza con 1»).
# 31 corridas de escenarios y robustez (A actual, B contrato, C carril en los corredores, D focalizado; variantes:
# modelo calibrado, semillas 2 a 5, demanda -10 % y +10 %, sin cruces que controlan el paso) y 12 de finalistas
# (esc0, altA, altE, altF con las semillas por defecto, 2 y 3). La variante «sin avenidas a 2 carriles» no se repite:
# con S19 las avenidas ya siguen OpenStreetMap salvo las 3 que Pedro confirmó (S4).
# La situación actual con el modelo calibrado (A) ya está corrida con S19 (03-12) y no se repite.
# Cuatro corridas a la vez. Una corrida con resumen_escenario.csv ya hecho se salta: si se corta, basta relanzarlo.
# Mantiene la computadora despierta mientras corren. Requiere la computadora enchufada.
# Uso (desde 02_DGM_Movilidad): powershell -ExecutionPolicy Bypass -File simulacion_sumo\correr_escenarios_s19.ps1
Add-Type -Namespace Win -Name Energia -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Win.Energia]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$dir = "simulacion_sumo\logs_escenarios_s19"
New-Item -ItemType Directory -Force $dir | Out-Null
Remove-Item "$dir\fin.txt" -ErrorAction SilentlyContinue
$comun = @("bahia", "reruteo", "scats", "vel_oficial", "coord", "fases", "sin_vueltas")
$esc = [ordered]@{
    "A" = @{ frec = "capa";     extra = @();                       carpeta = "calibrada_bahia_reruteo_scats" }
    "B" = @{ frec = "contrato"; extra = @();                       carpeta = "calibrada_contrato_bahia_reruteo_scats" }
    "C" = @{ frec = "capa";     extra = @("menos_carril");         carpeta = "calibrada_bahia_menoscarril_reruteo_scats" }
    "D" = @{ frec = "capa";     extra = @("menos_carril", "2b");   carpeta = "calibrada_bahia_menoscarril_reruteo_scats_2b" }
}
$variantes = [ordered]@{
    "base" = @{ cruce = "jc"; v = @(); suf = "" }
    "seed2" = @{ cruce = "jc"; v = @("seed2"); suf = "_seed2" }
    "seed3" = @{ cruce = "jc"; v = @("seed3"); suf = "_seed3" }
    "seed4" = @{ cruce = "jc"; v = @("seed4"); suf = "_seed4" }
    "seed5" = @{ cruce = "jc"; v = @("seed5"); suf = "_seed5" }
    "dem90" = @{ cruce = "jc"; v = @("dem90"); suf = "_dem90" }
    "dem110" = @{ cruce = "jc"; v = @("dem110"); suf = "_dem110" }
    "sinjc" = @{ cruce = "tlsflow_p25"; v = @(); suf = "" }
}
$cola = New-Object System.Collections.ArrayList
foreach ($vn in $variantes.Keys) {
    $va = $variantes[$vn]
    foreach ($en in $esc.Keys) {
        $e = $esc[$en]
        $carpeta = "$($e.carpeta)_vel_coord_fases_sinvueltas_$($va.cruce)$($va.suf)"
        $a = @("simulacion_sumo\09_buses.py", "ambos", "calibrada", $e.frec) + $comun + @($va.cruce) + $e.extra + $va.v
        [void]$cola.Add(@{ nombre = "${en}_$vn"; args = $a; carpeta = $carpeta })
    }
}
foreach ($f in @("esc0", "altA", "altE", "altF")) {
    foreach ($s in @("", "seed2", "seed3")) {
        $a = @("simulacion_sumo\09_buses.py", "ambos", "calibrada", $f) + $comun + @("jc")
        if ($s) { $a += $s }
        $n = if ($s) { "${f}_$s" } else { "${f}_seed1" }
        $suf = if ($s) { "_$s" } else { "" }
        [void]$cola.Add(@{ nombre = $n; args = $a; carpeta = "calibrada_${f}_bahia_reruteo_scats_vel_coord_fases_sinvueltas_jc$suf" })
    }
}
"inicio $(Get-Date -Format 'dd-MM HH:mm'); corridas en la lista: $($cola.Count)" | Out-File "$dir\avance.txt" -Encoding utf8
$activos = @()
foreach ($c in $cola) {
    if (Test-Path "simulacion_sumo\buses\$($c.carpeta)\resumen_escenario.csv") {
        "ya hecha: $($c.nombre)" | Out-File "$dir\avance.txt" -Append -Encoding utf8
        continue
    }
    while (@($activos | Where-Object { -not $_.HasExited }).Count -ge 4) { Start-Sleep -Seconds 20 }
    "inicio $($c.nombre) $(Get-Date -Format 'dd-MM HH:mm')" | Out-File "$dir\avance.txt" -Append -Encoding utf8
    $activos += Start-Process py -ArgumentList $c.args -NoNewWindow -PassThru `
        -RedirectStandardOutput "$dir\$($c.nombre).log" -RedirectStandardError "$dir\$($c.nombre).err"
}
$activos | Wait-Process
$hechas = @($cola | Where-Object { Test-Path "simulacion_sumo\buses\$($_.carpeta)\resumen_escenario.csv" }).Count
"fin $(Get-Date -Format 'dd-MM HH:mm'); con resumen: $hechas de $($cola.Count)" | Out-File "$dir\fin.txt" -Encoding utf8
[Win.Energia]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
