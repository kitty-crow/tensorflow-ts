# Core nightly builds

This directory retains the historical location of the Core nightly Cloud Functions. The maintained shared nightly trigger now lives in `scripts/cloud_funcs/trigger_nightly` at the repository root.

Install its dependencies from the root of the repository:

```sh
cd scripts/cloud_funcs/trigger_nightly
npm install
```

See [the shared Cloud Functions guide](../../../scripts/cloud_funcs/README.md) for deployment and scheduling details. Deployment requires an authorised Cloud project and a supported runtime.
