# Writing and publishing

## Status

Online editing requires the one-time authentication and GitHub Pages setup in `integrations/decap-auth/SETUP.md`. Until that setup is completed, `/admin/` shows a setup notice; it does not claim that publishing works.

## Articles: write locally

```sh
cd ~/Desktop/my-blog
npx hexo new post "My-New-Post"
npm run server
```

Write in `source/_posts/My-New-Post.md`; put photos in `source/_posts/My-New-Post/`. Use `{% asset_img photo.jpg Description %}`. Add `mathjax: true` in front matter for math.

Publish with one command:

```sh
npm run publish
```

This saves allowed local changes in a commit, fetches and rebases onto the remote `source` branch, validates a fresh build, and performs a normal non-force push. GitHub Actions then deploys. You do not have to remember to pull before writing.

A network failure leaves your commit local. Run the command again later. If another online edit arrives during publishing, Git rejects the push safely; run the command again. A local commit is not an online deployment.

On conflicts, publication stops. Either resolve the marked files, `git add` those files, then `git rebase --continue`, or use `git rebase --abort` to return to your saved local commit. Ask for help if unsure; never use force push. The command refuses an already-active rebase or staged changes. Unexpected untracked files outside the allowed folders are not auto-published.

**Do not use `npm run deploy` or `hexo deploy`.** They bypass synchronization and are obsolete after migration.

## Moments: write online

Open https://pandas-zwx.github.io/admin/ and log in with GitHub. Select Moments → New Moment, write your text, use Photos to select and upload local images, and Publish. A short title helps identify entries in the editor. Files live in `content/moments/*.yml`; uploads live in `source/images/moments/`.

Each moment's filename becomes its permanent ID and URL. Editing dates/text does not rename the file in the CMS. Do not manually rename the YAML file: that would change its comment thread. Comments open on each moment's independent detail page. Only the owner can edit; visitors with GitHub accounts can comment through Utterances.

The previous empty `source/_data/moments.yml` is no longer the data source.

## Appearance and backup

Theme: `_config.redefine.yml`; CSS: `source/css/pandas.css`; About: `source/about/index.md`; wallpaper: `source/images/background.jpg`.

Original post dates, ordering values, and links are preserved. The previous NexT theme and configuration snapshot remain in `/Users/zhaowenxuan/codex/blog-redesign-backup/`.

Source files now live on GitHub's `source` branch. The old `main` branch is a legacy generated-site backup; don't edit it or deploy to it manually. Credentials stay out of the source repository.
