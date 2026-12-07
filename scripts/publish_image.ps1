<#
.SYNOPSIS
    Build the TaxLens image and push it to GitHub Container Registry (docs/08-deployment-cicd.md).

.DESCRIPTION
    Builds ghcr.io/<owner>/taxlens:<tag> from the repo's Dockerfile, signs in to ghcr.io with a
    personal access token that has write:packages, and pushes. Until CI publishes images (day 21),
    this is how the image the Container Apps run gets to GHCR:

        $env:GHCR_TOKEN = "<classic PAT with write:packages>"
        .\scripts\publish_image.ps1                    # ghcr.io/sam15b/taxlens:manual-1
        .\scripts\publish_image.ps1 -Tag manual-2      # a new tag for the next manual deploy

    The token is piped to `docker login --password-stdin`, never put on a command line. Without
    GHCR_TOKEN the script asks for it.

    After the first push, make the package public once (GitHub > your profile > Packages > taxlens >
    Package settings > Change visibility), so Container Apps pulls it without a registry secret.
    Then check it with:

        .\scripts\publish_image.ps1 -CheckPublic

    which asks ghcr.io for the manifest anonymously, the way Container Apps will. Works on Windows
    PowerShell 5.1 and PowerShell 7.
#>
param(
    [string]$Tag = "manual-1",
    [string]$Owner = "sam15b",
    [string]$Repository = "https://github.com/Sam15b/TaxLens",
    # Build only: no login, no push.
    [switch]$NoPush,
    # Only check that the pushed tag can be pulled anonymously.
    [switch]$CheckPublic,
    # Print the docker commands instead of running them.
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
# Text piped to docker must not start with a byte order mark (Windows PowerShell 5.1 adds one)
$OutputEncoding = New-Object System.Text.UTF8Encoding $false

$name = "ghcr.io/$($Owner.ToLowerInvariant())/taxlens"
$image = "${name}:$Tag"
$root = Split-Path -Parent $PSScriptRoot

function Invoke-Docker([string[]]$Arguments, [string]$Stdin = $null) {
    Write-Host "docker $($Arguments -join ' ')"
    if ($DryRun) { return }
    if ($null -ne $Stdin) {
        $Stdin | & docker @Arguments
    } else {
        & docker @Arguments
    }
    if ($LASTEXITCODE -ne 0) { throw "docker $($Arguments[0]) failed (exit code $LASTEXITCODE)" }
}

function Test-PublicImage {
    # The registry API, anonymously: a public package hands out a pull token to anyone.
    $repo = $name.Substring("ghcr.io/".Length)
    try {
        $token = (Invoke-RestMethod "https://ghcr.io/token?scope=repository:${repo}:pull&service=ghcr.io").token
        $accept = "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, " +
            "application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json"
        $null = Invoke-WebRequest -UseBasicParsing -Method Head "https://ghcr.io/v2/$repo/manifests/$Tag" `
            -Headers @{ Authorization = "Bearer $token"; Accept = $accept }
    } catch {
        Write-Host "NOT PUBLIC: $image can't be pulled anonymously ($($_.Exception.Message))." -ForegroundColor Red
        Write-Host "Push it first, then open https://github.com/users/$Owner/packages/container/taxlens/settings"
        Write-Host "and change the visibility to Public."
        exit 1
    }
    Write-Host "ok  $image can be pulled anonymously: Container Apps needs no registry secret."
}

if ($CheckPublic) {
    Test-PublicImage
    exit 0
}

# The source label links the package to the repository on GitHub.
Invoke-Docker @("build", "--label", "org.opencontainers.image.source=$Repository", "-t", $image, $root)
if ($NoPush) {
    Write-Host "built $image (not pushed)"
    exit 0
}

$token = $env:GHCR_TOKEN
if (-not $token -and -not $DryRun) {
    $secure = Read-Host "GitHub token with write:packages for $Owner" -AsSecureString
    $token = [Runtime.InteropServices.Marshal]::PtrToStringAuto(
        [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
}
Invoke-Docker @("login", "ghcr.io", "--username", $Owner, "--password-stdin") $token
Invoke-Docker @("push", $image)

Write-Host ""
Write-Host "pushed $image"
Write-Host "First push? Make the package public: https://github.com/users/$Owner/packages/container/taxlens/settings"
Write-Host "Then check: .\scripts\publish_image.ps1 -CheckPublic -Tag $Tag"
Write-Host "Deploy it: set IMAGE=$image in infra/config.env and run infra/deploy.sh"
