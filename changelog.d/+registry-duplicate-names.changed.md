**Core:** registry names are now unique: registering a different factory under
an existing name raises `ValueError` instead of silently replacing the
component (re-registering the same factory stays a no-op), and entry-point
discovery warns when a plugin name is shadowed by an already-registered
component instead of skipping it silently.