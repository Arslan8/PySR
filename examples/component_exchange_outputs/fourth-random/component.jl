module M_cx_7c343741b7b5c24b716a48e35428a1d7b5d0060481a5ab12a4a7e1d5dd0b8d81
function cx_70ffccb1cd017a0a4dacd03d8bae4b1975525fe295c7501d23cd0445bd294889(a0::Float32)
    t0 = *(a0, a0)
    isfinite(t0) || return Float32(NaN)
    return isfinite(t0) ? t0 : Float32(NaN)
end
function cx_7c343741b7b5c24b716a48e35428a1d7b5d0060481a5ab12a4a7e1d5dd0b8d81(a0::Float32)
    t0 = cx_70ffccb1cd017a0a4dacd03d8bae4b1975525fe295c7501d23cd0445bd294889(a0)
    isfinite(t0) || return Float32(NaN)
    t2 = *(t0, a0)
    isfinite(t2) || return Float32(NaN)
    t4 = *(a0, t2)
    isfinite(t4) || return Float32(NaN)
    return isfinite(t4) ? t4 : Float32(NaN)
end
const entry = cx_7c343741b7b5c24b716a48e35428a1d7b5d0060481a5ab12a4a7e1d5dd0b8d81
function batch(X::AbstractMatrix{Float32})
    size(X,2) == 1 || throw(DimensionMismatch("wrong component arity"))
    y = Float32[entry(X[i,1]) for i in axes(X,1)]
    all(isfinite, y) || fill!(y, eltype(X)(NaN))
    return y
end
end
