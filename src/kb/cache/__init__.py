"""Redis caches (Phase 7.3; D-152, D-153): query embeddings and signed final answers.

Redis is an optimisation only. Every Redis failure is a bypass (counted, logged by class, never
raised), and correctness never depends on it: the answer cache key carries the org's corpus
epoch, which is read from the database.
"""
