param(
    [Parameter(Mandatory=$true)][string]$Url,
    [Parameter(Mandatory=$true)][string]$Out,
    [Parameter(Mandatory=$true)][int64]$Size,
    [double]$ChunkMB = 2,
    [int]$Workers = 4,
    [int]$MaxRetries = 6,
    [int]$CurlMaxTime = 1800
)
$ErrorActionPreference = 'Stop'
$chunk = [int64]($ChunkMB * 1MB)
$parts = "$Out.parts"
New-Item -ItemType Directory -Force -Path $parts | Out-Null
$n = [int][math]::Ceiling($Size / $chunk)
$queue = [System.Collections.Generic.Queue[int]]::new()
$retries = @{}
for ($i = 0; $i -lt $n; $i++) {
    $start = [int64]$i * $chunk
    $end = [math]::Min($start + $chunk - 1, $Size - 1)
    $expected = $end - $start + 1
    $part = Join-Path $parts ("part_{0:d5}" -f $i)
    if ((Test-Path $part) -and ((Get-Item $part).Length -eq $expected)) { continue }
    $queue.Enqueue($i)
    $retries[$i] = 0
}
$active = @{}
$completed = $n - $queue.Count
$t0 = Get-Date
Write-Output "curl-ps: $n parts, $($queue.Count) to fetch, $Workers workers, chunk $ChunkMB MB"
while ($queue.Count -gt 0 -or $active.Count -gt 0) {
    while ($active.Count -lt $Workers -and $queue.Count -gt 0) {
        $i = $queue.Dequeue()
        $start = [int64]$i * $chunk
        $end = [math]::Min($start + $chunk - 1, $Size - 1)
        $part = Join-Path $parts ("part_{0:d5}" -f $i)
        if (Test-Path $part) { Remove-Item -Force $part -ErrorAction SilentlyContinue }
        $args = @('-sS','-L','--max-time',$CurlMaxTime.ToString(),'-r',"$start-$end",'-o',$part,$Url)
        $p = Start-Process -FilePath 'curl.exe' -ArgumentList $args -PassThru -WindowStyle Hidden
        $active[$i] = $p
    }
    Start-Sleep -Seconds 2
    foreach ($i in @($active.Keys)) {
        $p = $active[$i]
        if ($p.HasExited) {
            $active.Remove($i)
            $start = [int64]$i * $chunk
            $end = [math]::Min($start + $chunk - 1, $Size - 1)
            $expected = $end - $start + 1
            $part = Join-Path $parts ("part_{0:d5}" -f $i)
            $ok = (Test-Path $part) -and ((Get-Item $part).Length -eq $expected)
            if ($ok) {
                $completed++
                $el = ((Get-Date) - $t0).TotalSeconds
                Write-Output ("{0}/{1} parts done, elapsed {2:n0}s" -f $completed, $n, $el)
            } else {
                $retries[$i] = $retries[$i] + 1
                Write-Output ("part {0} incomplete (retry {1}/{2})" -f $i, $retries[$i], $MaxRetries)
                if ($retries[$i] -ge $MaxRetries) { throw "part $i failed after $MaxRetries retries" }
                $queue.Enqueue($i)
            }
        }
    }
}
Write-Output "curl-ps: all $n parts complete"
