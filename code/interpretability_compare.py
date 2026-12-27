"""Legacy entry point; uses the same validated fixed-target study driver.

Cross-model comparison is not used as evidence of explanation-method
agreement. Explicitly document a separate model comparison protocol instead.
"""
from run_disagreement_study import main

if __name__ == "__main__":
    raise SystemExit(main())
