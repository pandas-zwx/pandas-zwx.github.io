# One-time setup (no paid plan or custom domain required)

## 1. Cloudflare Worker

Sign in at https://dash.cloudflare.com/ . Open Workers & Pages, create a Worker named `pandas-zwx-oauth` (the Hello World starter is sufficient). In Edit Code, replace the starter with the complete contents of `worker.mjs`, then deploy.

Copy the actual Worker URL, such as `https://pandas-zwx-oauth.24211510018.workers.dev`. Do not use this example literally.

## 2. GitHub OAuth App

Open https://github.com/settings/applications/new while signed in as `pandas-zwx`.

- Application name: `Pandas Moments Editor`
- Homepage URL: `https://pandas-zwx.github.io/admin/`
- Authorization callback URL: **your actual Worker URL** followed by `/callback`
- Device flow: leave disabled

Create the app. Copy its Client ID and generate a Client Secret.

In the Worker → Settings → Variables and Secrets, add the Client ID as a variable and the Client Secret as an encrypted secret:

- `GITHUB_CLIENT_ID`: the Client ID
- `GITHUB_CLIENT_SECRET`: the Client Secret

Deploy the updated Worker. Never commit or share the secret in chat. The OAuth permission is `public_repo`; the bridge allows only `pandas-zwx` and verifies repository write access. GitHub OAuth scopes apply to the user's public repositories, not only this repository.

## 3. Connect editor

Tell the assistant the **public Worker URL only**, or run:

```sh
node tools/configure-admin.cjs https://pandas-zwx-oauth.24211510018.workers.dev
npm run publish
```

## 4. GitHub Pages

Open https://github.com/pandas-zwx/pandas-zwx.github.io/settings/pages . Set **Build and deployment → Source → GitHub Actions**.

In Settings → Environments → `github-pages`, allow the `source` branch to deploy if deployment branch restrictions are present.

Check https://github.com/pandas-zwx/pandas-zwx.github.io/actions for a successful **Build and publish blog** run. Re-run the workflow's failed jobs if the first run happened before changing Pages settings.

## 5. Acceptance check

Open `/admin/`, log in, create a real moment, choose an image using the Photos field, and publish. Verify the workflow succeeds, the moment appears, and its detail page has a separate Utterances discussion. Then test editing the moment: its URL must remain unchanged.

Existing article comments use their original pathname and repository. Utterances must remain installed for this repository: https://github.com/apps/utterances . Visitors need a GitHub account to comment. Deleting a moment removes its page but does not delete its GitHub issue/history.
