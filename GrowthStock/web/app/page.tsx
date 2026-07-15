import { Card, CardTitle } from "@/components/Card";
import { CostCard } from "@/components/CostCard";
import { NewRunForm } from "@/components/NewRunForm";
import { RunsTable } from "@/components/RunsTable";

export default function Page() {
  return (
    <div className="space-y-6">
      <NewRunForm />
      <CostCard />
      <Card>
        <CardTitle hint="auto-refreshes when runs are active">Recent Runs</CardTitle>
        <RunsTable />
      </Card>
    </div>
  );
}
