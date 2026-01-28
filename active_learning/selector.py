def priority(confidence, drift, camera_health):
    return 0.5 * (1 - confidence) + 0.3 * drift + 0.2 * (1 - camera_health)
