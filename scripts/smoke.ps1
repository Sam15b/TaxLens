<#
.SYNOPSIS
    End-to-end smoke test of a running TaxLens stack: ready -> user -> token -> /ask -> /ingest ->
    indexed -> /review. Exits non-zero at the first failure.

.DESCRIPTION
    Against the compose stack (default), after `docker compose up -d --build`:
        .\scripts\smoke.ps1
    Against a local `uv run uvicorn` + `uv run python -m taxlens.worker.indexer --loop`:
        .\scripts\smoke.ps1 -Local

    Each run creates a new user (smoke-<stamp>@example.com) and workspace ("Smoke <stamp>") with a
    random password that is piped to create_user (never an argument). /ask and /review need an LLM
    key, and indexing needs Pinecone (PINECONE_API_KEY in .env). Works on Windows PowerShell 5.1.
#>
param(
    [string]$ApiUrl = "http://localhost:8000",
    [string]$Pdf = (Join-Path $PSScriptRoot "..\tests\fixtures\sample_tds_certificate.pdf"),
    [int]$TimeoutSeconds = 300,
    [switch]$Local
)

$ErrorActionPreference = "Stop"
# Text piped to create_user must not start with a byte order mark (Windows PowerShell 5.1 adds one)
$OutputEncoding = New-Object System.Text.UTF8Encoding $false
$started = Get-Date

function Write-Step([string]$message) {
    $elapsed = [int]((Get-Date) - $started).TotalSeconds
    Write-Host ("[{0,4}s] ok  {1}" -f $elapsed, $message)
}

function Stop-Smoke([string]$message) {
    Write-Host "FAILED: $message" -ForegroundColor Red
    exit 1
}

function Invoke-Api([string]$Method, [string]$Path, $Body = $null, [hashtable]$Headers = @{}) {
    $params = @{ Method = $Method; Uri = "$ApiUrl$Path"; Headers = $Headers }
    if ($null -ne $Body) {
        $params.Body = ($Body | ConvertTo-Json -Depth 5)
        $params.ContentType = "application/json"
    }
    try {
        return Invoke-RestMethod @params
    } catch {
        Stop-Smoke "$Method $Path -> $($_.Exception.Message) $($_.ErrorDetails.Message)"
    }
}

try {
    # 1) the API answers /ready
    $deadline = (Get-Date).AddSeconds(120)
    while ($true) {
        try { $null = Invoke-RestMethod "$ApiUrl/ready" -TimeoutSec 5; break } catch { }
        if ((Get-Date) -gt $deadline) { Stop-Smoke "$ApiUrl/ready did not answer within 120 s" }
        Start-Sleep -Seconds 2
    }
    Write-Step "GET /ready"

    # 2) a fresh user and workspace (the password goes through stdin)
    $stamp = Get-Date -Format "yyyyMMddHHmmss"
    $email = "smoke-$stamp@example.com"
    $workspaceName = "Smoke $stamp"
    $password = ([guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")).Substring(0, 32)
    $createArgs = @("-m", "scripts.create_user", "--email", $email,
        "--workspace", $workspaceName, "--password-stdin")
    if ($Local) {
        $output = $password | & uv run python @createArgs 2>&1
    } else {
        $output = $password | & docker compose exec -T api python @createArgs 2>&1
    }
    if ($LASTEXITCODE -ne 0) { Stop-Smoke "create_user failed: $output" }
    $line = $output | Where-Object { "$_" -match "^created workspace .*\(([0-9a-f-]{36})\)$" } |
        Select-Object -First 1
    if (-not $line) { Stop-Smoke "create_user did not report the new workspace: $output" }
    $null = "$line" -match "\(([0-9a-f-]{36})\)$"
    $workspaceId = $Matches[1]
    Write-Step "created $email in workspace $workspaceId"

    # 3) a token
    try {
        $token = Invoke-RestMethod -Method Post -Uri "$ApiUrl/auth/token" `
            -Body @{ username = $email; password = $password }
    } catch {
        Stop-Smoke "POST /auth/token -> $($_.Exception.Message) $($_.ErrorDetails.Message)"
    }
    $headers = @{ Authorization = "Bearer $($token.access_token)"; "X-Workspace-Id" = $workspaceId }
    Write-Step "POST /auth/token (scopes: $($token.scope))"

    # 4) a question
    $answer = Invoke-Api Post "/ask" @{ question = "What is the TDS rate on rent under section 194I?" } $headers
    if (-not $answer.answer) { Stop-Smoke "/ask returned no answer" }
    Write-Step "POST /ask (route $($answer.route), $($answer.citations.Count) citation(s), model $($answer.model))"

    # 5) upload the fixture PDF (curl.exe: Windows PowerShell 5.1 has no multipart -Form)
    if (-not (Test-Path $Pdf)) { Stop-Smoke "fixture not found: $Pdf" }
    $raw = & curl.exe -sS -w "`n%{http_code}" -X POST "$ApiUrl/ingest" `
        -H "Authorization: Bearer $($token.access_token)" -H "X-Workspace-Id: $workspaceId" `
        -F "file=@$((Resolve-Path $Pdf).Path);type=application/pdf" -F "doc_type=client_doc"
    $status = $raw[-1]
    $body = ($raw[0..($raw.Count - 2)] -join "`n")
    if ($status -ne "202") { Stop-Smoke "POST /ingest -> HTTP $status $body" }
    $ingested = $body | ConvertFrom-Json
    Write-Step "POST /ingest -> document $($ingested.document_id) ($($ingested.status))"

    # 6) wait for the worker
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ($true) {
        $doc = Invoke-Api Get "/documents/$($ingested.document_id)" $null $headers
        if ($doc.status -eq "indexed") { break }
        if ($doc.status -in @("failed", "needs_ocr")) { Stop-Smoke "indexing ended as $($doc.status)" }
        if ((Get-Date) -gt $deadline) {
            Stop-Smoke "still '$($doc.status)' after $TimeoutSeconds s: is the worker running?"
        }
        Start-Sleep -Seconds 3
    }
    Write-Step "indexed: $($doc.chunk_count) chunk(s), $($doc.pii_entities_masked) PII value(s) masked"

    # 7) review it
    $review = Invoke-Api Post "/review" @{ document_id = $ingested.document_id } $headers
    if (-not $review.summary) { Stop-Smoke "/review returned no summary" }
    Write-Step "POST /review ($($review.document_type), $($review.findings.Count) finding(s))"
} catch {
    Stop-Smoke $_.Exception.Message
}

Write-Host "SMOKE PASSED in $([int]((Get-Date) - $started).TotalSeconds) s" -ForegroundColor Green
exit 0
