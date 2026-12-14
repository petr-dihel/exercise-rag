# Cross-node communication and rolling updates in Kubernetes

The client calls `http://api:8080/` every half second. Cluster DNS resolves the Service name. The Service selects ready API Pods by the `app: api` label. Each new HTTP connection can land on either replica.

```text
Worker A   client ──► api Service ──┬──► API Pod on worker A  (LOCAL)
                                    └──► API Pod on worker B  (CROSS)
```

One kind control plane and two workers run as Docker containers on one machine. Both roles use the same Python image with different arguments. Kubernetes supplies each Pod's node name via the downward API. The client prints both node names and the responding Pod and version. A CROSS line demonstrates an actual cross-node request. The Service is internal to the cluster.

## Prepare once from the repository root

Use Docker on Linux, [kind](https://kind.sigs.k8s.io/docs/user/quick-start/) v0.33.0 and kubectl v1.37.0 on PATH or in `.cache/k8s/`. Initial setup downloads the node and Python images. The wrapper uses a dedicated kubeconfig in `.cache/k8s/config` and selects the `kind-o2-demo` context by default. For an existing cluster, `.cache/k8s/cluster-name` can hold its kind name without the `kind-` prefix.

```bash
./kubernetes/demo create
./kubernetes/demo build
./kubernetes/demo deploy
./kubernetes/demo show
```

The build loads both image tags directly into kind. A delivery pipeline could run tests, build an immutable image for each commit, push it to a registry, update the manifest with that digest, allow pulling, apply it and check readiness and requests. No registry or model credentials are needed here.

## Verify the rollout

1. Run `./kubernetes/demo show`. Match the Pod names and node placement to the client logs.
2. Run `./kubernetes/demo watch` in the first terminal. Leave it running.
3. In a second terminal run `./kubernetes/demo update`. Watch responses switch from v1 to v2 and check for ERROR lines. Only the API changes. The image version is the only intentional difference.
4. Run `./kubernetes/demo rollback` to explicitly restore the known v1 image. Confirm with `./kubernetes/demo show`. Stop watching with Ctrl+C.

Run `./kubernetes/demo inspect` to match endpoints to Pod addresses or `./kubernetes/demo pods` to watch replacements.

The Deployment can add one extra Pod and must keep two available during a planned update. The HTTP probe gates readiness. A replacement must stay ready for five seconds before counting as available. Spreading each revision by hostname lets the extra Pod fit while balancing the final pair. The readiness check only exercises the small HTTP handler. Sampled requests cannot establish continuous availability.

To remove this local cluster and its workloads, run `./kubernetes/demo delete`. The cached tools and Docker images remain.

## Sample results

During a local update and rollback on 13 December 2026, 42 of 86 sampled requests crossed nodes and 44 stayed local. Both versions served both routes. No errors appeared in the sample. Old Pods may briefly appear as Terminating after their replacements are available.
