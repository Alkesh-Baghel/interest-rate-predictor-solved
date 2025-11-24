interface BuyMortgageCardProps {
  title: string;
  rate: string;
  apr: string;
  points: string;
  pointsCost: string;
  features: string[];
  popular?: boolean;
  isPlaceholder?: boolean;
  onCalculate?: () => void;
}

export default function BuyMortgageCard({
  title,
  rate,
  apr,
  points,
  pointsCost,
  features,
  popular = false,
  isPlaceholder = false,
  onCalculate,
}: BuyMortgageCardProps) {
  if (isPlaceholder) {
    return (
      <div className="w-full h-full rounded-2xl border border-white/60 bg-gradient-to-br from-zinc-800/50 to-zinc-900/50 flex items-center justify-center min-h-[539px]">
        <div className="text-white/40 text-center px-8">
          <p className="font-satoshi text-lg">Additional mortgage options</p>
        </div>
      </div>
    );
  }

  return (
    <div className="relative w-full rounded-2xl border border-white/60 p-7 flex flex-col bg-black">
      {popular && (
        <div className="absolute top-7 right-7">
          <div className="inline-flex items-center justify-center px-2.5 pb-0.5 rounded-full bg-brand-orange">
            <span className="font-satoshi font-bold text-base text-white leading-5 tracking-[-0.64px]">
              Most popular
            </span>
          </div>
        </div>
      )}

      <h3 className="font-clash font-semibold text-[32px] leading-10 text-white mb-12">
        {title}
      </h3>

      <div className="rounded-2xl bg-[#3F3E3E] p-5 mb-8">
        <div className="grid grid-cols-2 gap-8 mb-6">
          <div>
            <p className="font-satoshi font-medium text-base leading-5 text-white mb-1.5">
              Rate
            </p>
            <p className="font-clash font-semibold text-[28px] leading-8 text-white">
              {rate}
            </p>
          </div>
          <div>
            <p className="font-satoshi font-medium text-base leading-5 text-white mb-1.5">
              APR
            </p>
            <p className="font-clash font-semibold text-[28px] leading-8 text-white">
              {apr}
            </p>
          </div>
        </div>
        <div>
          <p className="font-satoshi font-medium text-base leading-5 text-white mb-1">
            Points (cost)
          </p>
          <p className="font-clash font-semibold text-[22px] leading-8 text-white">
            {points} ({pointsCost})
          </p>
        </div>
      </div>

      <div className="space-y-6 mb-10">
        {features.map((feature, index) => (
          <div key={index} className="flex items-start gap-4">
            <div className="w-1.5 h-1.5 rounded-full bg-white flex-shrink-0 mt-2" />
            <span className="font-satoshi font-medium text-xl leading-5 text-white">
              {feature}
            </span>
          </div>
        ))}
      </div>

      <button
        type="button"
        className="w-full rounded-[42px] border-2 border-white py-3 mb-5 hover:bg-white/10 transition-colors"
        onClick={onCalculate}
      >
        <span className="font-satoshi font-medium text-2xl text-white">
          Calculate rate
        </span>
      </button>

      <div className="text-center">
        <button className="font-satoshi font-bold text-xl text-white hover:text-white/80 transition-colors">
          See sample loan terms
        </button>
      </div>
    </div>
  );
}
