module M_cx_70ffccb1cd017a0a4dacd03d8bae4b1975525fe295c7501d23cd0445bd294889
function cx_70ffccb1cd017a0a4dacd03d8bae4b1975525fe295c7501d23cd0445bd294889(a0::Float32)
    t0 = *(a0, a0)
    isfinite(t0) || return Float32(NaN)
    return isfinite(t0) ? t0 : Float32(NaN)
end
const entry = cx_70ffccb1cd017a0a4dacd03d8bae4b1975525fe295c7501d23cd0445bd294889
function batch(X::AbstractMatrix{Float32})
    size(X,2) == 1 || throw(DimensionMismatch("wrong component arity"))
    y = Float32[entry(X[i,1]) for i in axes(X,1)]
    all(isfinite, y) || fill!(y, eltype(X)(NaN))
    return y
end
end
