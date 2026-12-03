import sys
sys.path.insert(0, 'backend')
import research_tests.test_research_app as t
print("REAL_CKPT:", t.REAL_CKPT)
print("REAL_CKPT_EXISTS:", t.REAL_CKPT_EXISTS)
