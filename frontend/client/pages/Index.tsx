  import { useEffect, useState, useCallback, useMemo } from "react";
import { useNavigate } from "react-router-dom";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  ReferenceDot,
} from "recharts";
import { House, RefreshCw, TrendingUp, Shield, Star } from "lucide-react";
import BuyMortgageCard from "../components/BuyMortgageCard";

type RefinanceResponse = {
  refinance?: {
    comparison?: {
      monthly_savings?: number;
      break_even_months?: number | null;
      lifetime_interest_savings?: number;
      net_lifetime_savings?: number;
      closing_costs?: number;
    };
    current?: {
      payment?: number;
      balance_remaining?: number;
      interest_remaining?: number;
      term_months_remaining?: number;
      rate?: number;
    };
    refinance?: {
      payment?: number;
      loan_amount?: number;
      total_interest?: number;
      closing_costs_paid_now?: number;
      ltv?: number | null;
      rate?: number;
      term_years?: number;
    };
    schedule?: {
      months: number[];
      cumulative_savings: number[];
      break_even_month?: number | null;
      original_payoff_month?: number | null;
    };
  };
};

type ForecastPoint = { date: string; rate: number };

export default function Index() {
  const navigate = useNavigate();
  const [activeTab, setActiveTab] = useState<"buy" | "refinance">("refinance");

  // Hero forecast state
  const [forecastHorizon, setForecastHorizon] = useState<6 | 12 | 24>(12);
  const [forecastData, setForecastData] = useState<ForecastPoint[]>([]);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastError, setForecastError] = useState<string | null>(null);

  // Buy products (FRED) state
  const [products, setProducts] = useState<any[]>([]);
  const [productsLoading, setProductsLoading] = useState(false);
  const [productsError, setProductsError] = useState<string | null>(null);

  // Embedded mortgage advisor form state (for Buy tiles)
  const [showAdvisorForm, setShowAdvisorForm] = useState(false);
  const [selectedProductId, setSelectedProductId] = useState<string | null>(null);
  const [mortgageForm, setMortgageForm] = useState({
    property_value: "450000",
    downpayment: "90000",
    loan_amount: "360000",
    loan_term_years: "30",
    credit_score: "740",
    dti_ratio: "0.36",
    income_stability_years: "3",
    buydown_points: "0",
    reserves_months: "2",
    state: "CA",
    property_type: "primary_res",
    location_risk: "medium",
    employment_type: "w2",
    loan_type: "conventional",
    loan_purpose: "purchase",
  });

  const [refiForm, setRefiForm] = useState({
    current_balance: "200000",
    current_rate: "6.200",
    current_term_months: "360",
    origination_year: "2019",
    new_loan_amount: "200000",
    new_rate: "5.000",
    new_term_months: "360",
    closing_costs: "1000",
  });

  const [refiResult, setRefiResult] = useState<RefinanceResponse | null>(null);
  const [refiLoading, setRefiLoading] = useState(false);
  const [refiError, setRefiError] = useState<string | null>(null);

  function updateRefiField(field: keyof typeof refiForm, value: string) {
    setRefiForm((prev) => ({ ...prev, [field]: value }));
  }

  function updateMortgageField(field: keyof typeof mortgageForm, value: string) {
    setMortgageForm((prev) => ({ ...prev, [field]: value }));
  }

  function openAdvisorFormForProduct(p: any) {
    const id = p?.id as string | undefined;
    let loan_type = "conventional";
    let loan_term_years = "30";

    if (id === "30_fha") {
      loan_type = "fha";
      loan_term_years = "30";
    } else if (id === "30_va") {
      loan_type = "va";
      loan_term_years = "30";
    } else if (id === "15_fixed") {
      loan_type = "conventional";
      loan_term_years = "15";
    } else if (id === "5_1_arm") {
      loan_type = "conventional";
      loan_term_years = "30";
    }

    setMortgageForm((prev) => ({
      ...prev,
      loan_type,
      loan_term_years,
    }));
    setSelectedProductId(id ?? null);
    setShowAdvisorForm(true);
  }

  function parseNumber(value: string): number {
    const cleaned = value.replace(/[^0-9.\-]/g, "");
    const n = parseFloat(cleaned);
    return Number.isFinite(n) ? n : 0;
  }

  async function handleRefiSubmit() {
    if (refiLoading) return;
    setRefiLoading(true);
    setRefiError(null);

    try {
      const nowYear = new Date().getFullYear();
      const origYear = parseInt(refiForm.origination_year || String(nowYear), 10);
      const yearsElapsed = Math.max(0, nowYear - (Number.isFinite(origYear) ? origYear : nowYear));

      const payload = {
        current_balance: parseNumber(refiForm.current_balance),
        current_rate: parseNumber(refiForm.current_rate),
        original_term_years: parseNumber(refiForm.current_term_months) / 12 || 30,
        years_elapsed: yearsElapsed,
        new_rate: parseNumber(refiForm.new_rate),
        new_term_years: parseNumber(refiForm.new_term_months) / 12 || 30,
        closing_costs: parseNumber(refiForm.closing_costs),
        property_value: parseNumber(refiForm.new_loan_amount),
        cash_out_amount: 0,
      };

      const res = await fetch("http://127.0.0.1:5000/api/refinance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = (await res.json().catch(() => ({}))) as any;

      if (!res.ok) {
        throw new Error(data?.error || "Refinance calculation failed");
      }

      setRefiResult(data as RefinanceResponse);
    } catch (err: any) {
      setRefiError(err?.message ?? "Something went wrong");
    } finally {
      setRefiLoading(false);
    }
  }

  const refiSchedule = refiResult?.refinance?.schedule;
  const scheduleData = refiSchedule
    ? refiSchedule.months.map((m, idx) => ({
        month: m,
        savings: refiSchedule.cumulative_savings[idx] ?? 0,
      }))
    : [];
  const finalScheduleSavings = scheduleData.length ? scheduleData[scheduleData.length - 1].savings : null;
  const lifetimeSavingsValue = finalScheduleSavings ?? refiResult?.refinance?.comparison?.net_lifetime_savings ?? refiResult?.refinance?.comparison?.lifetime_interest_savings ?? null;
  const monthlySavingsValue = refiResult?.refinance?.comparison?.monthly_savings ?? null;
  const lifetimeNarrative = useMemo(() => {
    if (lifetimeSavingsValue === null) return null;
    const absValue = Math.abs(lifetimeSavingsValue);
    const formatted = `$${absValue.toLocaleString("en-US", {
      minimumFractionDigits: 0,
      maximumFractionDigits: 0,
    })}`;
    return lifetimeSavingsValue >= 0
      ? `Over the full term you're on track to save ${formatted} compared to your current loan.`
      : `Over the full term you'd pay ${formatted} more by refinancing versus staying with your current loan.`;
  }, [lifetimeSavingsValue]);

  const getSavingsAtMonth = useCallback(
    (target: number | null | undefined) => {
      if (!refiSchedule || !target) return null;
      const idx = refiSchedule.months.findIndex((m: number) => m === target);
      if (idx === -1) return null;
      return {
        month: target,
        savings: refiSchedule.cumulative_savings[idx] ?? 0,
      };
    },
    [refiSchedule]
  );

  const costBreakEvenPoint = useMemo(() => {
    if (scheduleData.length) {
      const recovered = scheduleData.find((point) => point.savings >= 0);
      if (recovered) return recovered;
    }
    return getSavingsAtMonth(refiSchedule?.break_even_month);
  }, [scheduleData, getSavingsAtMonth, refiSchedule?.break_even_month]);
  const originalPayoffPoint = useMemo(() => getSavingsAtMonth(refiSchedule?.original_payoff_month), [getSavingsAtMonth, refiSchedule?.original_payoff_month]);
  const breakEvenDisplayValue = costBreakEvenPoint?.month ?? refiResult?.refinance?.comparison?.break_even_months ?? null;

  const forecastDomain = useMemo<[number, number]>(() => {
    if (!forecastData.length) {
      return [5, 8];
    }
    const rates = forecastData.map((point) => Number(point.rate));
    const minRate = Math.min(...rates);
    const maxRate = Math.max(...rates);
    const spread = Math.max(maxRate - minRate, 0);
    const padding = Math.max(spread * 0.2, 0.05);
    const lower = Number((minRate - padding).toFixed(4));
    const upper = Number((maxRate + padding).toFixed(4));
    return [lower, upper];
  }, [forecastData]);

  // Fetch base rate forecast for hero graph
  useEffect(() => {
    let cancelled = false;
    async function loadForecast() {
      setForecastLoading(true);
      setForecastError(null);
      try {
        const res = await fetch(`http://127.0.0.1:5000/api/forecast?horizon=${forecastHorizon}&ensemble=true`);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error((data as any)?.error || "Forecast request failed");
        }

        const f = ((data as any)?.forecast ?? data ?? {}) as any;
        const dates: string[] = Array.isArray(f.dates) ? f.dates : [];
        const central: any[] | undefined = Array.isArray(f.central) ? f.central : undefined;
        const ratesArr: any[] = central && central.length ? central : Array.isArray(f.rates) ? f.rates : [];

        const points: ForecastPoint[] = dates.map((d: any, idx: number) => ({
          date: String(d),
          rate: Number(ratesArr[idx] ?? 0),
        }));

        // Temporary debug to verify data shape in the browser console
        // eslint-disable-next-line no-console
        console.log("/api/forecast response", data, "mapped points", points.length);

        if (!cancelled) {
          setForecastData(points);
        }
      } catch (err: any) {
        if (!cancelled) {
          setForecastError(err?.message ?? "Unable to load forecast");
          setForecastData([]);
        }
      } finally {
        if (!cancelled) {
          setForecastLoading(false);
        }
      }
    }

    loadForecast();
    return () => {
      cancelled = true;
    };
  }, [forecastHorizon]);

  // Fetch mortgage products for Buy tiles
  useEffect(() => {
    let cancelled = false;
    async function loadProducts() {
      setProductsLoading(true);
      setProductsError(null);
      try {
        const res = await fetch("/api/mortgage_products");
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error((data as any)?.error || "Failed to load mortgage products");
        }
        if (!cancelled) {
          setProducts(((data as any)?.products as any[]) || []);
        }
      } catch (err: any) {
        if (!cancelled) {
          setProductsError(err?.message ?? "Unable to load products");
          setProducts([]);
        }
      } finally {
        if (!cancelled) {
          setProductsLoading(false);
        }
      }
    }

    loadProducts();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="min-h-screen bg-brand-beige">
      {/* Header */}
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

      {/* Hero Section */}
      <section className="max-w-[1920px] mx-auto px-4 sm:px-8 lg:px-[133px] py-8 lg:py-12">
        <div className="space-y-6">
          <div>
            <h1 className="font-clash text-xl sm:text-2xl lg:text-[28px] font-semibold leading-tight lg:leading-[34px]">
              The Real Expert{" "}
              <span className="text-brand-orange">Mortgage Advice</span>
            </h1>
            <p className="mt-3 text-[15px] sm:text-[16px] font-medium leading-6 text-black max-w-2xl">
              We simplify the process and secure the best rates so you can see
              what you can afford and move forward right away.
            </p>
          </div>

          {/* Hero forecast graph full width below text */}
          <div className="bg-white border border-brand-gray-border rounded-2xl p-4 lg:p-6 flex flex-col h-full">
            <div className="flex items-center justify-between mb-4">
              <h4 className="font-clash text-[18px] font-semibold">Rate forecast</h4>
              <div className="inline-flex bg-black text-white rounded-full p-1 text-xs sm:text-sm font-satoshi">
                {[6, 12, 24].map((h) => (
                  <button
                    key={h}
                    type="button"
                    className={`px-3 py-1 rounded-full transition-colors ${
                      forecastHorizon === h
                        ? "bg-white text-black"
                        : "text-white/70 hover:text-white"
                    }`}
                    onClick={() => setForecastHorizon(h as 6 | 12 | 24)}
                  >
                    {h}M
                  </button>
                ))}
              </div>
            </div>
            <div className="h-64 sm:h-72 lg:h-80">
              {forecastLoading ? (
                <div className="h-full flex items-center justify-center text-sm text-gray-500">
                  Loading forecast...
                </div>
              ) : forecastError ? (
                <div className="h-full flex items-center justify-center text-sm text-red-500">
                  {forecastError}
                </div>
              ) : forecastData.length === 0 ? (
                <div className="h-full flex items-center justify-center text-sm text-gray-500">
                  No forecast data available.
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={forecastData} margin={{ left: -16, right: 8, top: 8, bottom: 0 }}>
                    <XAxis
                      dataKey="date"
                      tickFormatter={(d) => d.slice(2, 7)}
                      tick={{ fontSize: 11 }}
                      tickLine={false}
                      axisLine={{ stroke: "#E5E7EB" }}
                    />
                    <YAxis
                      domain={forecastDomain}
                      tickFormatter={(v) => `${v.toFixed(2)}%`}
                      tick={{ fontSize: 11 }}
                      tickLine={false}
                      axisLine={{ stroke: "#E5E7EB" }}
                    />
                    <Tooltip
                      formatter={(value: any) => `${Number(value).toFixed(3)}%`}
                      labelFormatter={(label) => label}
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
      </section>

      {/* Refinance Calculator Section */}
      <section className="max-w-[1920px] mx-auto px-4 sm:px-8 lg:px-[133px] py-8 lg:py-14">
        {/* Toggle above card */}
        <div className="mb-4">
          <div className="inline-flex bg-black text-white rounded-full p-1">
            <button
              type="button"
              className={`px-4 py-2 rounded-full text-sm font-satoshi font-medium transition-colors ${
                activeTab === "buy"
                  ? "bg-white text-black"
                  : "text-white/70 hover:text-white"
              }`}
              onClick={() => setActiveTab("buy")}
            >
              Buy
            </button>
            <button
              type="button"
              className={`px-4 py-2 rounded-full text-sm font-satoshi font-medium transition-colors ${
                activeTab === "refinance"
                  ? "bg-white text-black"
                  : "text-white/70 hover:text-white"
              }`}
              onClick={() => setActiveTab("refinance")}
            >
              Refinance
            </button>
          </div>
        </div>

        {/* Content switches between Buy offers and Refinance calculator */}
        {activeTab === "buy" ? (
          <div className="bg-black rounded-[32px] p-6 lg:p-10">
            <div className="mb-6 lg:mb-8">
              <h2 className="font-clash text-[22px] sm:text-[26px] font-semibold text-white leading-[34px] mb-3">
                Today's mortgage options
              </h2>
              <p className="text-white font-satoshi text-[16px] sm:text-[18px] font-medium leading-7 max-w-[813px]">
                Based on typical 30-year fixed products. These are illustrative
                options to help you compare payments and points.
              </p>
            </div>

            {!showAdvisorForm && (
              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5 lg:gap-6 mb-6 transition-all duration-300 ease-out">
                {productsLoading && (
                  <div className="col-span-full text-center text-white/60 text-sm">
                    Loading product rates...
                  </div>
                )}
                {productsError && !productsLoading && (
                  <div className="col-span-full text-center text-red-400 text-sm">
                    {productsError}
                  </div>
                )}

                {!productsLoading &&
                  !productsError &&
                  products.map((p, index) => {
                    const rateText =
                      typeof p.rate === "number" ? `${p.rate.toFixed(3)}%` : "-";
                    const aprText =
                      typeof p.apr === "number" ? `${p.apr.toFixed(3)}%` : "-";
                    const pointsText =
                      typeof p.points === "number" ? p.points.toFixed(3) : "-";

                    // Simple illustrative dollar cost: points% of a 275k notional
                    const notional = 275_000;
                    const costDollar =
                      typeof p.points === "number"
                        ? (p.points / 100) * notional
                        : undefined;
                    const pointsCostText =
                      typeof costDollar === "number"
                        ? `$${costDollar.toLocaleString("en-US", {
                            minimumFractionDigits: 2,
                            maximumFractionDigits: 2,
                          })}`
                        : "-";

                    return (
                      <BuyMortgageCard
                        key={p.id ?? index}
                        title={p.title ?? ""}
                        rate={rateText}
                        apr={aprText}
                        points={pointsText}
                        pointsCost={pointsCostText}
                        features={Array.isArray(p.features) ? p.features : []}
                        popular={p.id === "30_fixed"}
                        onCalculate={() => openAdvisorFormForProduct(p)}
                      />
                    );
                  })}

                {/* Placeholder and illustration tile remain static */}
                <BuyMortgageCard
                  title=""
                  rate=""
                  apr=""
                  points=""
                  pointsCost=""
                  features={[]}
                  isPlaceholder
                />

                <div className="rounded-2xl border border-white/60 overflow-hidden min-h-[420px]">
                  <img
                    src="https://api.builder.io/api/v1/image/assets/TEMP/e8afa091f531be1a859637d94715b8a8803ad9f1?width=1000"
                    alt="Mortgage information"
                    className="w-full h-full object-cover"
                  />
                </div>
              </div>
            )}

            {showAdvisorForm && (
              <div className="mt-4 bg-[#3F3E3E] rounded-[28px] p-5 lg:p-7 transition-all duration-300 ease-out">
                <div className="flex items-center justify-between mb-6">
                  <div>
                    <h3 className="font-clash text-[22px] sm:text-[26px] font-semibold text-white">
                      Mortgage details
                    </h3>
                    {selectedProductId && (
                      <p className="mt-1 text-sm text-white/70 font-satoshi">
                        Based on product: <span className="font-semibold">{selectedProductId}</span>
                      </p>
                    )}
                  </div>
                  <button
                    type="button"
                    className="text-white/70 hover:text-white text-sm font-satoshi"
                    onClick={() => setShowAdvisorForm(false)}
                  >
                    Back to mortgage options
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-5 mb-6">
                  <FormField
                    label="Property value"
                    value={mortgageForm.property_value}
                    prefix="$"
                    onChange={(v) => updateMortgageField("property_value", v)}
                  />
                  <FormField
                    label="Down payment"
                    value={mortgageForm.downpayment}
                    prefix="$"
                    onChange={(v) => updateMortgageField("downpayment", v)}
                  />
                  <FormField
                    label="Loan amount"
                    value={mortgageForm.loan_amount}
                    prefix="$"
                    onChange={(v) => updateMortgageField("loan_amount", v)}
                  />
                  <FormField
                    label="Loan term (years)"
                    value={mortgageForm.loan_term_years}
                    suffix="yrs"
                    onChange={(v) => updateMortgageField("loan_term_years", v)}
                  />
                  <FormField
                    label="Credit score"
                    value={mortgageForm.credit_score}
                    onChange={(v) => updateMortgageField("credit_score", v)}
                  />
                  <FormField
                    label="DTI ratio"
                    value={mortgageForm.dti_ratio}
                    onChange={(v) => updateMortgageField("dti_ratio", v)}
                  />
                  <FormField
                    label="Income stability (years)"
                    value={mortgageForm.income_stability_years}
                    suffix="yrs"
                    onChange={(v) => updateMortgageField("income_stability_years", v)}
                  />
                  <FormField
                    label="Buydown points"
                    value={mortgageForm.buydown_points}
                    onChange={(v) => updateMortgageField("buydown_points", v)}
                  />
                  <FormField
                    label="Reserves (months)"
                    value={mortgageForm.reserves_months}
                    suffix="mo"
                    onChange={(v) => updateMortgageField("reserves_months", v)}
                  />
                  <div className="space-y-4">
                    <label className="text-white font-satoshi text-[16px] font-semibold">
                      State
                    </label>
                    <div className="border border-white rounded-[10px] px-3 py-2.5 bg-transparent">
                      <select
                        className="w-full bg-transparent outline-none text-white font-satoshi text-[16px] font-medium"
                        value={mortgageForm.state}
                        onChange={(e) => updateMortgageField("state", e.target.value)}
                      >
                        <option value="CA">CA</option>
                        <option value="NY">NY</option>
                        <option value="TX">TX</option>
                        <option value="FL">FL</option>
                        <option value="IL">IL</option>
                      </select>
                    </div>
                  </div>
                  <div className="space-y-4">
                    <label className="text-white font-satoshi text-[18px] font-semibold">
                      Property type
                    </label>
                    <div className="border border-white rounded-[10px] px-3 py-2.5 bg-transparent">
                      <select
                        className="w-full bg-transparent outline-none text-white font-satoshi text-[16px] font-medium"
                        value={mortgageForm.property_type}
                        onChange={(e) => updateMortgageField("property_type", e.target.value)}
                      >
                        <option value="primary_res">Primary residence</option>
                        <option value="second_home">Second home</option>
                        <option value="investment">Investment</option>
                      </select>
                    </div>
                  </div>
                  <div className="space-y-4">
                    <label className="text-white font-satoshi text-[18px] font-semibold">
                      Location risk
                    </label>
                    <div className="border border-white rounded-[10px] px-3 py-2.5 bg-transparent">
                      <select
                        className="w-full bg-transparent outline-none text-white font-satoshi text-[16px] font-medium"
                        value={mortgageForm.location_risk}
                        onChange={(e) => updateMortgageField("location_risk", e.target.value)}
                      >
                        <option value="low">Low</option>
                        <option value="medium">Medium</option>
                        <option value="high">High</option>
                      </select>
                    </div>
                  </div>
                  <div className="space-y-4">
                    <label className="text-white font-satoshi text-[18px] font-semibold">
                      Employment type
                    </label>
                    <div className="border border-white rounded-[10px] px-3 py-2.5 bg-transparent">
                      <select
                        className="w-full bg-transparent outline-none text-white font-satoshi text-[16px] font-medium"
                        value={mortgageForm.employment_type}
                        onChange={(e) => updateMortgageField("employment_type", e.target.value)}
                      >
                        <option value="w2">W-2</option>
                        <option value="self_employed">Self-employed</option>
                      </select>
                    </div>
                  </div>
                  <div className="space-y-4">
                    <label className="text-white font-satoshi text-[18px] font-semibold">
                      Loan program
                    </label>
                    <div className="border border-white rounded-[10px] px-3 py-2.5 bg-transparent">
                      <select
                        className="w-full bg-transparent outline-none text-white font-satoshi text-[16px] font-medium"
                        value={mortgageForm.loan_type}
                        onChange={(e) => updateMortgageField("loan_type", e.target.value)}
                      >
                        <option value="conventional">Conventional</option>
                        <option value="fha">FHA</option>
                        <option value="va">VA</option>
                        <option value="usda">USDA</option>
                        <option value="jumbo">Jumbo</option>
                      </select>
                    </div>
                  </div>
                  <div className="space-y-4">
                    <label className="text-white font-satoshi text-[18px] font-semibold">
                      Loan purpose
                    </label>
                    <div className="border border-white rounded-[10px] px-3 py-2.5 bg-transparent">
                      <select
                        className="w-full bg-transparent outline-none text-white font-satoshi text-[16px] font-medium"
                        value={mortgageForm.loan_purpose}
                        onChange={(e) => updateMortgageField("loan_purpose", e.target.value)}
                      >
                        <option value="purchase">Purchase</option>
                        <option value="cash_out">Cash-out refi</option>
                        <option value="investment">Investment</option>
                      </select>
                    </div>
                  </div>
                </div>

                <button
                  type="button"
                  className="w-full bg-brand-orange text-white py-4 px-8 rounded-[100px] font-clash text-[22px] font-medium hover:bg-brand-orange-dark transition-colors"
                  onClick={() =>
                    navigate("/mortgage-advisor", {
                      state: { productId: selectedProductId, form: mortgageForm },
                    })
                  }
                >
                  Calculate
                </button>
              </div>
            )}

            <div className="text-center">
              <p className="font-satoshi font-bold text-lg text-white/60">
                Last Updated 22/10/2025
              </p>
            </div>
          </div>
        ) : (
          <div className="bg-black rounded-[28px] p-5 lg:p-10">
            <div className="flex flex-col lg:flex-row gap-6 lg:gap-10">
              {/* Left Column - Form */}
              <div className="lg:w-[386px] flex-shrink-0">
                <h2 className="font-clash text-[20px] sm:text-[24px] font-semibold text-white leading-[30px] mb-2">
                  Refinance Calculator
                </h2>
                <p className="text-white font-satoshi text-[15px] sm:text-[17px] font-medium leading-6 mb-4 lg:mb-5">
                  Whether you're a first-time buyer or experienced homeowner, we
                  have mortgage solutions tailored to your specific needs.
                </p>

                <div className="space-y-4">
                  <FormField
                    label="Current loan amount"
                    value={refiForm.current_balance}
                    prefix="$"
                    onChange={(v) => updateRefiField("current_balance", v)}
                  />
                  <FormField
                    label="Interest rate"
                    value={refiForm.current_rate}
                    suffix="%"
                    onChange={(v) => updateRefiField("current_rate", v)}
                  />
                  <FormField
                    label="Current term"
                    value={refiForm.current_term_months}
                    suffix="mo"
                    onChange={(v) => updateRefiField("current_term_months", v)}
                  />
                  <FormField
                    label="Origination year"
                    value={refiForm.origination_year}
                    onChange={(v) => updateRefiField("origination_year", v)}
                  />
                  <FormField
                    label="New loan amount"
                    value={refiForm.new_loan_amount}
                    prefix="$"
                    onChange={(v) => updateRefiField("new_loan_amount", v)}
                  />
                  <FormField
                    label="New interest rate"
                    value={refiForm.new_rate}
                    suffix="%"
                    onChange={(v) => updateRefiField("new_rate", v)}
                  />
                  <FormField
                    label="New term"
                    value={refiForm.new_term_months}
                    suffix="mo"
                    onChange={(v) => updateRefiField("new_term_months", v)}
                  />
                  <FormField
                    label="Refinance fees"
                    value={refiForm.closing_costs}
                    prefix="$"
                    onChange={(v) => updateRefiField("closing_costs", v)}
                  />
                </div>
                {refiError && (
                  <p className="mt-3 text-sm text-red-400">{refiError}</p>
                )}

                <button
                  className="mt-5 w-full bg-brand-orange text-white py-3 px-5 rounded-[80px] font-clash text-[15px] font-medium hover:bg-brand-orange-dark transition-colors disabled:opacity-60 disabled:cursor-not-allowed"
                  type="button"
                  onClick={handleRefiSubmit}
                  disabled={refiLoading}
                >
                  {refiLoading ? "Calculating..." : "Calculate"}
                </button>
              </div>

              {/* Right Column - Results */}
              <div className="flex-1">
                {/* Results Card */}
                <div className="bg-[#3F3E3E] rounded-2xl p-5 mb-5">
                  <p className="text-white/60 text-center font-clash text-[18px] font-semibold leading-6 mb-1.5">
                    Monthly savings
                  </p>
                  <h3 className="text-white text-center font-clash text-[38px] lg:text-[48px] font-semibold leading-[52px] mb-5">
                    {monthlySavingsValue !== null
                      ? `$${monthlySavingsValue.toLocaleString("en-US", {
                          minimumFractionDigits: 0,
                          maximumFractionDigits: 0,
                        })} /mo`
                      : "$178 /mo"}
                  </h3>
                  <div className="h-[1px] bg-[#A2A1A1] mb-5"></div>
                  <div className="grid grid-cols-2 lg:grid-cols-3 gap-4">
                    <ResultItem
                      label="New payment"
                      value={
                        refiResult?.refinance?.refinance?.payment !== undefined
                          ? `$${refiResult.refinance.refinance.payment.toLocaleString("en-US", {
                              minimumFractionDigits: 0,
                              maximumFractionDigits: 0,
                            })}`
                          : "$1,047"
                      }
                    />
                    <ResultItem
                      label="Break even"
                      value={
                        breakEvenDisplayValue !== null && breakEvenDisplayValue !== undefined
                          ? `${breakEvenDisplayValue.toString()} Months`
                          : "6 Months"
                      }
                    />
                    <ResultItem
                      label="Costs"
                      value={
                        refiResult?.refinance?.comparison?.closing_costs !== undefined
                          ? `$${refiResult.refinance.comparison.closing_costs.toLocaleString("en-US", {
                              minimumFractionDigits: 0,
                              maximumFractionDigits: 0,
                            })}`
                          : "$1,000"
                      }
                    />
                    <ResultItem
                      label="Lifetime savings"
                      value={
                        lifetimeSavingsValue !== undefined && lifetimeSavingsValue !== null
                          ? `$${lifetimeSavingsValue.toLocaleString("en-US", {
                              minimumFractionDigits: 0,
                              maximumFractionDigits: 0,
                            })}`
                          : "-$29,928"
                      }
                    />
                  </div>
                  {lifetimeNarrative && (
                    <p className="mt-4 text-white/80 text-sm leading-relaxed text-center lg:text-left">
                      {lifetimeNarrative}
                    </p>
                  )}
                </div>

                {/* Graph */}
                <div className="bg-white border border-brand-gray-border rounded-lg p-6 mt-8">
                  <h4 className="font-clash text-[30px] font-semibold mb-6">
                    Total Savings Over Time
                  </h4>
                  <div className="h-64">
                    {scheduleData.length > 0 ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={scheduleData} margin={{ left: -16, right: 8, top: 8, bottom: 0 }}>
                          <XAxis
                            dataKey="month"
                            tick={{ fontSize: 12 }}
                            tickLine={false}
                            axisLine={{ stroke: "#E5E7EB" }}
                          />
                          <YAxis
                            tickFormatter={(v) => `$${Math.round(v / 1000)}K`}
                            tick={{ fontSize: 12 }}
                            tickLine={false}
                            axisLine={{ stroke: "#E5E7EB" }}
                          />
                          <Tooltip
                            formatter={(value: any) =>
                              `$${Number(value).toLocaleString("en-US", {
                                minimumFractionDigits: 0,
                                maximumFractionDigits: 0,
                              })}`
                            }
                            labelFormatter={(label) => `Month ${label}`}
                          />
                          {costBreakEvenPoint && (
                            <ReferenceLine
                              x={costBreakEvenPoint.month}
                              stroke="#9CA3AF"
                              strokeDasharray="3 3"
                            />
                          )}
                          {costBreakEvenPoint && (
                            <ReferenceDot
                              x={costBreakEvenPoint.month}
                              y={costBreakEvenPoint.savings}
                              r={6}
                              fill="#0EA5E9"
                              stroke="#0EA5E9"
                              label={{
                                value: "Fee Break-Even",
                                position: "top",
                                fill: "#0EA5E9",
                                fontSize: 12,
                              }}
                            />
                          )}
                          {originalPayoffPoint && (
                            <ReferenceDot
                              x={originalPayoffPoint.month}
                              y={originalPayoffPoint.savings}
                              r={6}
                              fill="#F97316"
                              stroke="#F97316"
                              label={{
                                value: "Original Payoff",
                                position: "bottom",
                                fill: "#F97316",
                                fontSize: 12,
                              }}
                            />
                          )}
                          <Line
                            type="monotone"
                            dataKey="savings"
                            stroke="#F07639"
                            strokeWidth={3}
                            dot={false}
                            isAnimationActive={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    ) : (
                      <div className="h-full flex items-center justify-center text-sm text-gray-500">
                        Run a refinance calculation to see savings over time.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* CTA Section */}
      <section className="max-w-[1920px] mx-auto px-4 sm:px-8 lg:px-[96px] py-10 lg:py-16">
        <div className="border border-brand-gray-border rounded-[36px] p-6 lg:p-12 grid lg:grid-cols-2 gap-6 items-center">
          <div className="flex justify-center">
            <img
              src="https://api.builder.io/api/v1/image/assets/TEMP/c4476f5cb233c37d19e8227ba6a53940a213026d?width=1265"
              alt="Don't wait illustration"
              className="w-full max-w-[520px] h-auto"
            />
          </div>
          <div>
            <h2 className="font-ibm text-3xl sm:text-[34px] lg:text-[44px] font-bold leading-tight lg:leading-[50px] mb-4">
              Don't Wait on Your Mortgage
            </h2>
            <p className="text-[16px] sm:text-[18px] font-medium leading-7 text-black mb-6">
              Ready to take the next step? Get in touch today for a free,
              no-obligation consultation.
            </p>
            <button className="bg-brand-orange text-white py-4 px-8 rounded-[80px] font-clash text-lg font-medium hover:bg-brand-orange-dark transition-colors">
              Contact Us Now
            </button>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-brand-gray-border max-w-[1920px] mx-auto px-4 sm:px-8 lg:px-[111px] py-12">
        <div className="grid md:grid-cols-3 gap-12">
          <div>
            <div className="flex items-center gap-3 mb-8">
              <img
                src="/SnapInterest_02.png"
                alt="Snaphomz Mortgages"
                className="h-12 sm:h-14 w-auto"
              />
            </div>
            <div className="space-y-4 font-satoshi text-[22px]">
              <p className="font-medium">Market Forecast</p>
              <p className="font-medium">Terms of Use</p>
              <p className="font-medium">Privacy Policy</p>
            </div>
          </div>

          <div className="space-y-4 font-satoshi text-[22px]">
            <p>1200 Chicago Drive, Suite 5001 Irvine, CA 92612</p>
            <p className="font-bold">288-908-5321</p>
            <p>
              Click <span className="text-brand-orange-dark">Contact Us</span> to
              submit concerns or questions
            </p>
          </div>

          <div className="font-satoshi text-[22px]">
            <p className="leading-8">
              Your home/property may be repossessed if you do not keep up
              repayments on your mortgage. You may have to pay a charge to exit an
              existing mortgage deal early. Think carefully before securing other
              debts against your property.
            </p>
          </div>
        </div>

        <div className="mt-12 pt-8 border-t border-brand-gray-border">
          <p className="font-satoshi text-[22px]">
            2025 Snaphomz Mortgage. All rights reserved
          </p>
        </div>
      </footer>
    </div>
  );
}

function Logo() {
  return (
    <img src="/SnapInterest_02.png" alt="Snaphomz Mortgages" className="h-12 w-auto" />
  );
}

function FormField({
  label,
  value,
  prefix,
  suffix,
  onChange,
}: {
  label: string;
  value: string;
  prefix?: string;
  suffix?: string;
  onChange?: (value: string) => void;
}) {
  return (
    <div className="space-y-3">
      <label className="text-white font-satoshi text-[18px] font-semibold">
        {label}
      </label>
      <div className="border border-white rounded-[10px] px-3 py-2.5 flex items-center gap-2 bg-transparent">
        {prefix && (
          <span className="text-white font-satoshi text-[16px] font-medium">
            {prefix}
          </span>
        )}
        <input
          className="flex-1 bg-transparent outline-none text-white font-satoshi text-[15px] font-medium placeholder:text-white/50"
          value={value}
          onChange={(e) => onChange?.(e.target.value)}
        />
        {suffix && (
          <span className="text-white font-satoshi text-[16px] font-medium">
            {suffix}
          </span>
        )}
      </div>
    </div>
  );
}

function ResultItem({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <p className="text-white font-satoshi text-[18px] font-bold mb-1.5">
        {label}
      </p>
      <p className="text-white font-clash text-[22px] sm:text-[26px] font-semibold">
        {value}
      </p>
    </div>
  );
}

function MortgageCard({
  icon,
  title,
  description,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
}) {
  return (
    <div className="bg-[#F9FAFB] rounded-[26px] p-8">
      <div className="w-[52px] h-[52px] bg-brand-peach-light rounded-[10px] flex items-center justify-center mb-6">
        {icon}
      </div>
      <h3 className="font-clash text-[24px] font-semibold mb-4">{title}</h3>
      <p className="text-[22px] font-medium leading-8">{description}</p>
    </div>
  );
}

function BorrowField({ label, value }: { label: string; value: string }) {
  return (
    <div className="space-y-[22px]">
      <label className="text-black font-satoshi text-[22px] font-bold">
        {label}
      </label>
      <div className="border border-brand-input-gray rounded-[10px] px-6 py-[15px] bg-white">
        <span className="text-black font-satoshi text-[18px] font-medium">
          {value}
        </span>
      </div>
    </div>
  );
}
