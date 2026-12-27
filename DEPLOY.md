# Deploy RetinaQuant from GitHub to Streamlit Community Cloud

1. Obtain permission before placing lab-related code or research data on outside services. This package contains code and synthetic test generators, not lab images or exported results.
2. Create a **private** GitHub repository, e.g. RetinaQuant. Upload the CONTENTS of this folder, not its ZIP or the parent folder. GitHub root should contain app.py, analysis.py, viewer.py, local_files.py, requirements.txt, README.md, .streamlit/config.toml, and .gitignore. No .venv, microscopy data, notebooks or results.
3. Sign into https://share.streamlit.io/ and connect GitHub with permissions for the private repository.
4. Choose Create app, deploy an existing GitHub app, specify owner/RetinaQuant, main, app.py. In Advanced settings select Python 3.12. Select a custom subdomain if available.
5. Deploy. Inspect the resulting app and verify it requires authorization. Test with Synthetic demo first. A private repository normally yields a private app, but explicitly check sharing settings; don't set public visibility. Once approved, invite authorized viewers via the Share controls.
6. Do not enable RETINAQUANT_ENABLE_LOCAL_FILES in hosted configuration. The cloud server must never accept arbitrary server-side file paths from viewers. Uploading a file sends it to the hosted server; use authorized research data only. This demo deployment limits raw 2D TIFFs to 60 MB upload and 4 million pixels per channel. Cloud resource limits may still apply. Use the local app for full LIF/TIFF containers, or work with institutional IT for a secure large-file upload/processing service.

For local 5 GB+ files, see README: explicitly set the local flag and bind server to 127.0.0.1. The ZIP does not include credentials or configure GitHub/hosting for you.
