"""Job-ownership guard (plan AUTH-FULL-PIPELINE-AND-USER-SCOPING-PLAN.md).

Ownership lives on the job row ONLY (``TrackingJobs.userId``). Every other
table is reached through a job (partition key or ``jobId`` reference), so one
guard covers everything: a user who is not the job's owner gets 404 — not 403
— so other users' job ids are not enumerable.

Only the pure :func:`user_owns_job` predicate lives here (shared by every
service). The request-scoped helpers (``ensure_job_owner`` /
``job_ids_for_user``) stay in the Tracking API because they depend on its
``JobService`` and container.
"""

from __future__ import annotations

from typing import Any


def user_owns_job(user: Any, job: Any, disabled_mode: bool) -> bool:
    """True when ``user`` owns ``job``.

    A job with ``user_id == 0`` is unowned (a legacy row from before
    user-scoping, or a fixture/test job). In ``disabled`` mode the dev user
    is the only user, so unowned jobs resolve to the caller instead of
    404ing — this keeps local dev and the test suite working without
    stamping every pre-existing row. In ``oidc`` mode an unowned job is
    invisible to everyone (no data migration, per the plan).
    """
    if job.user_id == user.user_id:
        return True
    if job.user_id == 0:
        return disabled_mode
    return False


__all__ = ["user_owns_job"]
