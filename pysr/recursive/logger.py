"""Record the backend's cumulative full-data-equivalent evaluation count."""

from pysr.julia_import import jl
from pysr.logger_specs import AbstractLoggerSpec


class EvaluationCounter(AbstractLoggerSpec):
    def create_logger(self):
        return jl.seval("""
        begin
            if !isdefined(Main, :RecursiveDiscoveryCounter)
                @eval module RecursiveDiscoveryCounter
                    using SymbolicRegression, Logging
                    mutable struct Counter <: SymbolicRegression.AbstractSRLogger
                        evaluations::Float64
                    end
                    SymbolicRegression.get_logger(::Counter) = Logging.NullLogger()
                    function SymbolicRegression.logging_callback!(c::Counter; state, kws...)
                        c.evaluations = sum(sum, state.num_evals)
                    end
                end
            end
            RecursiveDiscoveryCounter.Counter(0.0)
        end
        """)

    def write_hparams(self, logger, hparams):
        self.evaluations = float(logger.evaluations)

    def close(self, logger):
        pass
