import { useEffect, useMemo, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";

type AdvisorLocationState = {
  state?: {
    productId?: string | null;
    form?: any;
  };
};

type CalculateResponse = {
  form?: any;
  calculation?: {
    base_rate?: number;
    final_rate?: number;
    monthly_payment?: number;
    total_interest?: number;
    ltv?: number;
  };
  base_rate_forecast?: any;
  final_rate_forecast?: any;
};

type ScheduleRow = {
  month: number;
  payment: number;
  principal: number;
  interest: number;
  balance: number;
};

export default function MortgageAdvisor() {
  const navigate = useNavigate();
  const location = useLocation() as AdvisorLocationState;
  const productId = location.state?.productId ?? null;
  const initialForm = (location.state?.form as any) || {};

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<CalculateResponse | null>(null);
  const [activePanel, setActivePanel] = useState<"breakdown" | "schedule">("breakdown");

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const payload = {
          ...initialForm,
          horizon: 24,
        };
        const res = await fetch("http://127.0.0.1:5000/api/calculate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const json = (await res.json().catch(() => ({}))) as CalculateResponse;
        if (!res.ok) {
          throw new Error((json as any)?.error || "Calculation failed");
        }
        if (!cancelled) {
          setData(json);
        }
      } catch (err: any) {
        if (!cancelled) {
          setError(err?.message ?? "Unable to load calculation");
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    load();
    return () => {
      cancelled = true;
    };
  }, []);

  const termYears = useMemo(() => {
    const raw = initialForm?.loan_term_years ?? initialForm?.loan_term ?? 30;
    const n = Number(raw);
    return Number.isFinite(n) && n > 0 ? n : 30;
  }, [initialForm]);

  const loanAmount = useMemo(() => {
    const n = Number(initialForm?.loan_amount ?? 0);
    return Number.isFinite(n) ? n : 0;
  }, [initialForm]);

  const propertyValue = useMemo(() => {
    const n = Number(initialForm?.property_value ?? 0);
    return Number.isFinite(n) ? n : 0;
  }, [initialForm]);

  const downPayment = useMemo(() => {
    const explicit = Number(initialForm?.downpayment ?? 0);
    if (Number.isFinite(explicit) && explicit > 0) return explicit;
    if (propertyValue && loanAmount) return propertyValue - loanAmount;
    return 0;
  }, [initialForm, propertyValue, loanAmount]);

  const calc = data?.calculation;
  const finalRate = calc?.final_rate ?? null;
  const monthlyPayment = calc?.monthly_payment ?? null;
  const totalInterest = calc?.total_interest ?? null;
  const ltvFromCalc = calc?.ltv ?? null;

  const annualRateForSchedule = useMemo(() => {
    if (typeof finalRate === "number") return finalRate;
    const fallback = Number(
      initialForm?.interest_rate ?? initialForm?.new_rate ?? initialForm?.rate
    );
    return Number.isFinite(fallback) ? fallback : null;
  }, [finalRate, initialForm]);

  const ltvDisplay = useMemo(() => {
    if (typeof ltvFromCalc === "number") return ltvFromCalc * 100;
    if (propertyValue) return (loanAmount / propertyValue) * 100;
    return null;
  }, [ltvFromCalc, propertyValue, loanAmount]);

  const totalCost = useMemo(() => {
    if (totalInterest == null || loanAmount === 0) return null;
    return loanAmount + totalInterest;
  }, [loanAmount, totalInterest]);

  // Simple monthly breakdown approximations
  const breakdown = useMemo(() => {
    const payment = monthlyPayment ?? 0;
    const tax = propertyValue ? (propertyValue * 0.007) / 12 : 0; // ~0.7%/yr
    const insurance = 150; // flat estimate
    const pmi = ltvDisplay && ltvDisplay > 80 ? (loanAmount * 0.005) / 12 : 0; // ~0.5%/yr when LTV>80
    const extras = tax + insurance + pmi;
    const principalInterest = Math.max(payment - extras, 0);
    return {
      principalInterest,
      propertyTax: tax,
      insurance,
      pmi,
      total: payment,
    };
  }, [monthlyPayment, propertyValue, ltvDisplay, loanAmount]);

  const scheduleStartDate = useMemo(() => {
    const rawDate =
      initialForm?.first_payment_date ||
      initialForm?.closing_date ||
      initialForm?.start_date;
    if (!rawDate) return null;
    const parsed = new Date(rawDate);
    if (Number.isNaN(parsed.getTime())) return null;
    parsed.setDate(1);
    return parsed;
  }, [initialForm]);

  const amortizationSchedule = useMemo<ScheduleRow[]>(() => {
    if (
      loanAmount <= 0 ||
      !monthlyPayment ||
      monthlyPayment <= 0 ||
      !termYears ||
      termYears <= 0 ||
      annualRateForSchedule == null
    ) {
      return [];
    }

    const monthlyRate = annualRateForSchedule / 100 / 12;
    const months = Math.max(Math.round(termYears * 12), 1);
    let balance = loanAmount;
    const rows: ScheduleRow[] = [];

    for (let month = 1; month <= months; month++) {
      const interest = monthlyRate > 0 ? balance * monthlyRate : 0;
      let principalPaid = monthlyPayment - interest;
      if (principalPaid < 0) principalPaid = 0;
      if (principalPaid > balance) principalPaid = balance;
      balance = Math.max(balance - principalPaid, 0);
      rows.push({
        month,
        payment: monthlyPayment,
        principal: principalPaid,
        interest,
        balance,
      });
      if (balance <= 0) break;
    }

    return rows;
  }, [loanAmount, monthlyPayment, termYears, annualRateForSchedule]);

  const schedulePreview = useMemo(() => amortizationSchedule.slice(0, 24), [amortizationSchedule]);

  // Forecast chart data from final_rate_forecast or base_rate_forecast
  const forecastPoints = useMemo(() => {
    const src = (data?.final_rate_forecast || data?.base_rate_forecast) as any;
    if (!src) return [] as { date: string; rate: number }[];
    const block = src.forecast ?? src;
    const dates: any[] = Array.isArray(block?.dates) ? block.dates : [];
    const central: any[] | undefined = Array.isArray(block?.central) ? block.central : undefined;
    const ratesArr: any[] = central && central.length ? central : Array.isArray(block?.rates) ? block.rates : [];
    return dates.map((d, idx) => ({ date: String(d), rate: Number(ratesArr[idx] ?? 0) }));
  }, [data]);

  return (
    <div className="min-h-screen bg-brand-beige">
      {/* Header (reuse main site styling) */}
      <header className="border-b border-brand-gray-border">
        <div className="max-w-[1920px] mx-auto px-4 sm:px-8 lg:px-[133px] h-[110px] flex items-center justify-between">
          <img
            src="/SnapInterest_02.png"
            alt="Snaphomz Mortgages"
            className="h-12 sm:h-14 w-auto"
          />
          <button className="bg-black text-white px-5 sm:px-6 py-2.5 rounded-3xl font-clash text-base sm:text-lg font-medium hover:bg-gray-900 transition-colors">
            Get Started
          </button>
        </div>
      </header>

      <main className="max-w-[1654px] mx-auto px-4 md:px-8 lg:px-[133px]">
        <div className="py-12 md:py-16 lg:py-20">
          {/* Top back button + title */}
          <div className="flex items-start gap-3 mb-6">
            <button
              type="button"
              onClick={() => navigate(-1)}
              className="w-16 h-16 rounded-xl border-[1.5px] border-[#D9D9D9] bg-white flex items-center justify-center hover:bg-gray-50 transition-colors"
            >
              <svg
                width="24"
                height="24"
                viewBox="0 0 24 24"
                fill="none"
                xmlns="http://www.w3.org/2000/svg"
              >
                <path
                  d="M20 12L4 12M4 12L10 6M4 12L10 18"
                  stroke="black"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </button>

            <div className="flex-1">
              <h1 className="font-clash text-[22px] md:text-[28px] font-semibold leading-[1.3] mb-1.5">
                Mortgage Advisor
              </h1>
              <p className="font-satoshi text-[15px] md:text-[18px] font-medium leading-[1.4]">
                Your personalised rate calculation
              </p>
              {productId && (
                <p className="mt-2 text-sm text-gray-600 font-satoshi">
                  Selected product: <span className="font-semibold">{productId}</span>
                </p>
              )}
              {error && (
                <p className="mt-2 text-sm text-red-500 font-satoshi">{error}</p>
              )}
            </div>

            <button className="hidden lg:flex items-center justify-center px-5 py-2.5 rounded-3xl border border-black font-clash text-lg font-medium">
              View Market Forecast
            </button>
          </div>

          {/* Hero result card + loan summary */}
          <div className="bg-black rounded-[28px] md:rounded-[40px] p-5 md:p-10 lg:p-14 mb-8 md:mb-10">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 lg:gap-12">
              <div>
                <p className="font-satoshi text-[17px] md:text-[20px] font-normal text-white mb-2">
                  Your Estimated Rate
                </p>
                <div className="flex items-baseline gap-4 mb-12">
                  <span className="font-satoshi text-[46px] md:text-[60px] font-black text-white leading-none">
                    {finalRate != null ? `${finalRate.toFixed(3)}%` : "-"}
                  </span>
                  <span className="font-satoshi text-[16px] md:text-[18px] font-normal text-white">
                    APR
                  </span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-8">
                  <div>
                    <p className="font-satoshi text-[18px] md:text-[20px] font-normal text-white mb-1.5">
                      Monthly Payment
                    </p>
                    <p className="font-clash text-[22px] md:text-[28px] font-semibold text-white">
                      {monthlyPayment != null
                        ? `$${monthlyPayment.toLocaleString("en-US", {
                            minimumFractionDigits: 2,
                            maximumFractionDigits: 2,
                          })}`
                        : "-"}
                    </p>
                  </div>

                  <div>
                    <p className="font-satoshi text-[20px] md:text-[24px] font-normal text-white mb-2">
                      Loan Terms
                    </p>
                    <p className="font-clash text-[26px] md:text-[34px] font-semibold text-white">
                      {termYears} Years
                    </p>
                  </div>
                </div>
              </div>

              <div className="bg-[#212121] rounded-2xl p-5 md:p-7">
                <div className="space-y-6">
                  <Row
                    label="Loan Amount"
                    value={
                      loanAmount
                        ? `$${loanAmount.toLocaleString("en-US", {
                            minimumFractionDigits: 0,
                            maximumFractionDigits: 0,
                          })}`
                        : "-"
                    }
                  />
                  <Row
                    label="Down Payment"
                    value={
                      downPayment
                        ? `$${downPayment.toLocaleString("en-US", {
                            minimumFractionDigits: 0,
                            maximumFractionDigits: 0,
                          })}`
                        : "-"
                    }
                  />
                  <Row
                    label="Property Value"
                    value={
                      propertyValue
                        ? `$${propertyValue.toLocaleString("en-US", {
                            minimumFractionDigits: 0,
                            maximumFractionDigits: 0,
                          })}`
                        : "-"
                    }
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Summary cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5 mb-10">
            <StatCard
              label="Total Interest"
              value={
                totalInterest != null
                  ? `$${totalInterest.toLocaleString("en-US", {
                      minimumFractionDigits: 0,
                      maximumFractionDigits: 0,
                    })}`
                  : "-"
              }
            />
            <StatCard
              label="Total Cost"
              value={
                totalCost != null
                  ? `$${totalCost.toLocaleString("en-US", {
                      minimumFractionDigits: 0,
                      maximumFractionDigits: 0,
                    })}`
                  : "-"
              }
            />
            <StatCard
              label="Total Payments"
              value={termYears ? String(termYears * 12) : "-"}
            />
            <StatCard
              label="LTV Ratio"
              value={
                ltvDisplay != null
                  ? `${ltvDisplay.toFixed(1)}%`
                  : "-"
              }
            />
          </div>

          <div className="flex items-center gap-3 mb-6">
            <div className="inline-flex bg-black text-white rounded-full p-1">
              <button
                type="button"
                className={`px-4 py-2 rounded-full text-sm md:text-base font-satoshi font-medium transition-colors ${
                  activePanel === "breakdown"
                    ? "bg-white text-black"
                    : "text-white/70 hover:text-white"
                }`}
                onClick={() => setActivePanel("breakdown")}
              >
                Monthly Breakdown
              </button>
              <button
                type="button"
                className={`px-4 py-2 rounded-full text-sm md:text-base font-satoshi font-medium transition-colors ${
                  activePanel === "schedule"
                    ? "bg-white text-black"
                    : "text-white/70 hover:text-white"
                }`}
                onClick={() => setActivePanel("schedule")}
              >
                Schedule
              </button>
            </div>
          </div>

          {/* Panel content */}
          {activePanel === "breakdown" ? (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-12">
              <div className="bg-white rounded-[32px] p-6 md:p-12">
                <h2 className="font-satoshi text-[24px] md:text-[28px] font-medium mb-6">
                  Monthly Payment Breakdown
                </h2>

                <div className="space-y-6 mb-8">
                  <BreakdownRow
                    label="Principal & Interest"
                    value={breakdown.principalInterest}
                  />
                  <BreakdownRow
                    label="Property Tax"
                    value={breakdown.propertyTax}
                  />
                  <BreakdownRow
                    label="Home Insurance"
                    value={breakdown.insurance}
                  />
                  <BreakdownRow label="PMI" value={breakdown.pmi} />
                </div>

                <div className="pt-6 border-t border-gray-200">
                  <div className="flex justify-between items-center mb-2">
                    <span className="font-satoshi text-[20px] md:text-[24px] font-bold">
                      Total Monthly Payment
                    </span>
                    <span className="font-satoshi text-[20px] md:text-[24px] font-black text-orange-600">
                      {monthlyPayment != null
                        ? `$${monthlyPayment.toLocaleString("en-US", {
                            minimumFractionDigits: 2,
                            maximumFractionDigits: 2,
                          })}`
                        : "-"}
                    </span>
                  </div>
                </div>
              </div>

              <div className="bg-white rounded-[32px] p-6 md:p-12">
                <h2 className="font-satoshi text-[24px] md:text-[28px] font-medium mb-4">
                  Rate Forecast
                </h2>

                <div className="h-[260px] md:h-[320px]">
                  {forecastPoints.length === 0 ? (
                    <div className="h-full flex items-center justify-center text-sm text-gray-500">
                      {loading ? "Loading forecast..." : "No forecast data available."}
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={forecastPoints} margin={{ left: -16, right: 8, top: 8, bottom: 0 }}>
                        <XAxis
                          dataKey="date"
                          tickFormatter={(d) => String(d).slice(2, 7)}
                          tick={{ fontSize: 11 }}
                          tickLine={false}
                          axisLine={{ stroke: "#E5E7EB" }}
                        />
                        <YAxis
                          tickFormatter={(v) => `${Number(v).toFixed(2)}%`}
                          tick={{ fontSize: 11 }}
                          tickLine={false}
                          axisLine={{ stroke: "#E5E7EB" }}
                        />
                        <Tooltip
                          formatter={(value: any) => `${Number(value).toFixed(3)}%`}
                          labelFormatter={(label) => String(label)}
                        />
                        <Line
                          type="monotone"
                          dataKey="rate"
                          stroke="#F07639"
                          strokeWidth={3}
                          dot={{ r: 3 }}
                          isAnimationActive={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <div className="bg-white rounded-[32px] p-6 md:p-12 mb-12">
              <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-4 mb-6">
                <div>
                  <h2 className="font-satoshi text-[24px] md:text-[28px] font-medium">
                    Amortization Schedule
                  </h2>
                  <p className="text-sm md:text-base text-gray-500 mt-1">
                    Showing first {schedulePreview.length || 0} months
                  </p>
                </div>
                {amortizationSchedule.length > schedulePreview.length && (
                  <span className="text-xs md:text-sm text-gray-400 font-medium">
                    {amortizationSchedule.length} total
                  </span>
                )}
              </div>

              {schedulePreview.length === 0 ? (
                <div className="h-[260px] flex items-center justify-center text-sm text-gray-500">
                  {loading ? "Loading schedule..." : "Schedule data unavailable."}
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="min-w-full table-fixed text-left">
                    <thead className="text-sm md:text-base text-gray-500">
                      <tr>
                        <th className="w-[60px] pb-3 font-medium">#</th>
                        <th className="w-[110px] pb-3 font-medium">Date</th>
                        <th className="pb-3 font-medium">Principal</th>
                        <th className="pb-3 font-medium">Interest</th>
                        <th className="pb-3 font-medium">Balance</th>
                      </tr>
                    </thead>
                    <tbody className="text-sm md:text-base">
                      {schedulePreview.map((row, idx) => {
                        const dateLabel = scheduleStartDate
                          ? formatMonthYear(addMonths(scheduleStartDate, idx))
                          : `Month ${row.month}`;
                        return (
                          <tr key={row.month} className="border-t border-gray-200">
                            <td className="py-2 md:py-3 font-semibold text-gray-700">{row.month}</td>
                            <td className="py-2 md:py-3 text-gray-600">{dateLabel}</td>
                            <td className="py-2 md:py-3 font-medium text-gray-900">
                              {formatCurrency(row.principal)}
                            </td>
                            <td className="py-2 md:py-3 text-gray-700">
                              {formatCurrency(row.interest)}
                            </td>
                            <td className="py-2 md:py-3 text-gray-700">
                              {formatCurrency(row.balance)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

function formatCurrency(amount: number) {
  const safe = Number.isFinite(amount) ? amount : 0;
  return `$${safe.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function addMonths(date: Date, count: number) {
  const clone = new Date(date.getTime());
  clone.setMonth(clone.getMonth() + count);
  return clone;
}

function formatMonthYear(date: Date) {
  return date.toLocaleDateString("en-US", {
    month: "short",
    year: "numeric",
  });
}


function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between items-center">
      <span className="font-satoshi text-[18px] md:text-[22px] font-medium text-white">
        {label}
      </span>
      <span className="font-clash text-[20px] md:text-[24px] font-semibold text-white">
        {value}
      </span>
    </div>
  );
}

function StatCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-brand-beige rounded-[26px] p-6 md:p-10 border border-brand-gray-border">
      <p className="font-satoshi text-[24px] md:text-[29px] font-normal mb-3">{label}</p>
      <p className="font-clash text-[32px] md:text-[40px] font-semibold">{value}</p>
    </div>
  );
}

function BreakdownRow({ label, value }: { label: string; value: number }) {
  return (
    <div className="flex justify-between items-center">
      <span className="font-satoshi text-[20px] md:text-[24px] font-normal">
        {label}
      </span>
      <span className="font-satoshi text-[24px] md:text-[28px] font-bold">
        {value
          ? `$${value.toLocaleString("en-US", {
              minimumFractionDigits: 2,
              maximumFractionDigits: 2,
            })}`
          : "$0"}
      </span>
    </div>
  );
}
