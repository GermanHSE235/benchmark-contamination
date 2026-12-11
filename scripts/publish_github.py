"""Publish the reviewed commit using an existing Git credential helper.

No credential is printed or stored by this script. It does not create tokens.
Run --check-auth first; --publish creates a public repository and pushes main/tag.
"""
import argparse
import json
import os
import subprocess
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = 'GermanHSE235'
REPO = 'benchmark-contamination'
parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument('--check-auth', action='store_true')
group.add_argument('--publish', action='store_true')
args = parser.parse_args()
environment = dict(os.environ, GIT_TERMINAL_PROMPT='0')
credential = subprocess.run(['git', 'credential', 'fill'],
                            input='protocol=https\nhost=github.com\n\n', text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=environment, cwd=ROOT, timeout=30)
fields = dict(line.split('=', 1) for line in credential.stdout.splitlines() if '=' in line)
token = fields.get('password')
if credential.returncode or not token:
    raise SystemExit('No existing GitHub HTTPS credential is available. Sign in through GitHub CLI or browser first.')


def request(path, data=None):
    headers = {'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2026-03-10', 'User-Agent': 'benchmark-contamination-submission'}
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request('https://api.github.com' + path, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        # Report status only, never authorization headers or credentials.
        if error.code == 404:
            return None
        raise SystemExit(f'GitHub API request failed with HTTP {error.code}.')


user = request('/user')
if not user or user.get('login', '').lower() != OWNER.lower():
    raise SystemExit('The existing credential is not authenticated as the requested owner.')
print('Authenticated as', user['login'])
if args.check_auth:
    raise SystemExit(0)
assert subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT).strip() == b'', 'Commit all reviewed changes first.'
subprocess.run(['git', 'rev-parse', '--verify', 'submission-v1'], check=True, cwd=ROOT)
repository = request(f'/repos/{OWNER}/{REPO}')
if repository is None:
    repository = request('/user/repos', {'name': REPO, 'private': False,
                                        'description': 'Controlled GSM8K contamination study with DistilGPT2, five detectors, executed notebook and reproducible results.',
                                        'auto_init': False})
else:
    if repository.get('private'):
        raise SystemExit('An existing private repository has this name; refusing to change its visibility.')
url = f'https://github.com/{OWNER}/{REPO}.git'
remotes = subprocess.check_output(['git', 'remote'], cwd=ROOT, text=True).splitlines()
if 'origin' in remotes:
    existing = subprocess.check_output(['git', 'remote', 'get-url', 'origin'], cwd=ROOT, text=True).strip()
    assert existing == url, 'Unexpected origin; refusing to replace it.'
else:
    subprocess.run(['git', 'remote', 'add', 'origin', url], check=True, cwd=ROOT)
subprocess.run(['git', 'push', '-u', 'origin', 'main'], check=True, cwd=ROOT, env=environment)
subprocess.run(['git', 'push', 'origin', 'submission-v1'], check=True, cwd=ROOT, env=environment)
local = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
remote = request(f'/repos/{OWNER}/{REPO}/commits/main')
assert remote['sha'] == local
print('Published and verified:', repository['html_url'])
print('Submission commit:', local)
