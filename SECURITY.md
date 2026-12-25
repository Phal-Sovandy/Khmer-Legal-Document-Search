# Security Policy

## Supported versions

Only the latest version on the `main` branch receives fixes.

## Reporting a vulnerability

Please do not report security problems in public issues.

Use GitHub's private reporting instead: open the repository's **Security**
tab and click **Report a vulnerability**. Include the steps to reproduce the
problem and what an attacker could do with it.

You should get a reply within 7 days. Once the problem is confirmed, a fix
will be released as soon as possible and you will be credited unless you ask
not to be.

## Scope

The web app (`app/server.py`) is meant to run locally on `127.0.0.1`. If you
expose it to a network, put it behind a reverse proxy, and don't run it with
more permissions than it needs.
