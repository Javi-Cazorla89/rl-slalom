"""Run the development pilots in one CPU slot while the Hopper benchmark runs."""
from jobs import setup, run


if __name__ == "__main__":
    setup()
    from training import completed
    from slalom import VIEWS
    for seed in range(70, 73):
        for view in VIEWS:
            if not completed(f"pilot_{view}_seed{seed}"):
                run(["ski.py", "pilot", view, seed])
    print("Pilots complete")
